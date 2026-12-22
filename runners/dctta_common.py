"""Shared DCTTA pipeline: adapt a model on test inputs (no ground truth), then restore and save.

This mirrors DCTTA's train_test_promptir.py main() step for step (same seeds, same order of
random operations, same crops), so PromptIR through this runner should reproduce the original
script's outputs. Model-specific code lives in the dctta_<model>.py runners, which supply:
  - load_model(args) -> nn.Module whose forward(x) returns the restored image tensor
  - train_prefixes: parameter-name prefixes DCTTA may update (PromptIR: prompt/encoder/decoder)
  - strip_prefix: wrapper prefix to remove before matching (e.g. "net." for a wrapped model)

Inputs/outputs match the zero-shot runners:
  --input_path  quoted glob, folder, single image, or a .txt list of image paths (one per line)
  --output_path folder; each output keeps its path relative to the inputs' common parent
Any other flags (e.g. --lr, --iterations, --patch_size) go to DCTTA's own option parser.
"""
import argparse
import logging
import os
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import optim
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ToTensor
from tqdm import tqdm

from dctta_core import tta
from dctta_core.options import parser as dctta_parser
from dctta_core.RDDM.net import ResidualDiffusionModel

DEVICE = torch.device(os.environ.get("DEVICE", "mps" if torch.backends.mps.is_available() else "cpu"))
IMG_EXTS = {".png", ".jpg", ".jpeg"}
GLOB_CHARS = set("*?[")


# ----------------------------------------------------------------------------- inputs
def expand_glob(pattern: str) -> list[Path]:
    """Path-based glob: split the pattern at its first wildcard component, glob the rest from there."""
    parts = Path(pattern).parts
    for i, part in enumerate(parts):
        if GLOB_CHARS & set(part):
            base = Path(*parts[:i]) if i else Path(".")
            return list(base.glob(str(Path(*parts[i:]))))
    p = Path(pattern)
    return [p] if p.exists() else []


def common_root(paths: list[Path]) -> Path:
    """Deepest folder shared by all paths (absolute, without following symlinks)."""
    if len(paths) == 1:
        return paths[0].absolute().parent
    prefix = []
    for comps in zip(*(p.absolute().parts for p in paths)):
        if all(c == comps[0] for c in comps):
            prefix.append(comps[0])
        else:
            break
    return Path(*prefix)


def list_inputs(input_path: str) -> tuple[list[Path], Path]:
    """Glob, folder, single image, or .txt list -> (sorted image paths, common root)."""
    src = Path(input_path)
    if src.suffix.lower() == ".txt":
        paths = [Path(ln.strip()) for ln in src.read_text().splitlines() if ln.strip()]
    elif src.is_dir():
        paths = list(src.iterdir())
    else:
        paths = expand_glob(input_path)
    paths = sorted(p for p in paths if p.suffix.lower() in IMG_EXTS)
    if not paths:
        raise FileNotFoundError(f"No images matched: {input_path}")
    return paths, common_root(paths)


class AdaptDataset(Dataset):
    """Random patch_size crops of the test inputs, as in DCTTA's PromptTrainDataset_Simple, but with no GT.

    DCTTA's dataset also crops the GT right after the input. We draw the same two random numbers and
    discard them, so every later crop is identical to the original script's. In place of the GT patch
    we return zeros, so adaptation cannot see ground truth by construction.
    """

    def __init__(self, paths: list[Path], names: list[str], patch_size: int, seed: int = 42):
        self.paths, self.names, self.patch_size = paths, names, patch_size
        random.seed(seed)                 # same seeding as PromptTrainDataset_Simple._set_seed()
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.toTensor = ToTensor()

    def _crop(self, img):
        H, W = img.shape[:2]
        if H < self.patch_size or W < self.patch_size:
            raise ValueError(f"image smaller than patch: {H}x{W}, patch={self.patch_size}")
        i = random.randint(0, H - self.patch_size)
        j = random.randint(0, W - self.patch_size)
        return img[i:i + self.patch_size, j:j + self.patch_size]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        lq = np.array(Image.open(self.paths[idx]).convert("RGB"))
        patch = self._crop(lq)
        H, W = lq.shape[:2]                                    # keep the RNG in step with DCTTA's GT crop
        random.randint(0, H - self.patch_size)
        random.randint(0, W - self.patch_size)
        t = self.toTensor(patch)
        return self.names[idx], t, torch.zeros_like(t)         # zeros instead of GT


def load_full(path: Path, base: int = 16):
    """Whole image, centre-cropped to a multiple of `base` (PromptIR's crop_img), as DCTTA's test set does."""
    img = np.array(Image.open(path).convert("RGB"))
    h, w = img.shape[:2]
    ch, cw = h % base, w % base
    img = img[ch // 2:h - ch + ch // 2, cw // 2:w - cw + cw // 2]
    return ToTensor()(img).unsqueeze(0)


# ----------------------------------------------------------------------------- DCTTA pieces
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)          # no-ops without CUDA
    torch.cuda.manual_seed_all(seed)


class Degradation(torch.nn.Module):
    """Copied from train_test_promptir.py (including its override of nn.Module.train)."""

    def __init__(self, opt):
        super().__init__()
        self.gene_net = ResidualDiffusionModel(opt, debug=False)

    def train(self, input, target, name):
        return self.gene_net.train(input, target, name)

    def sample(self, input, name):
        return self.gene_net.sample(input, name)


def setup_tta(opt, model, train_prefixes, strip_prefix, logger):
    """tta.configure_model + collect_params + Adam + SRTTA, with the trainable-name rule made model-agnostic.

    Original rule: a parameter is trainable if any prefix is a substring of the FIRST component of its
    name. Same rule here, after removing strip_prefix (so a wrapper's "net." doesn't hide the real names).
    """
    model.train()
    for k, v in model.named_parameters():
        name = k[len(strip_prefix):] if strip_prefix and k.startswith(strip_prefix) else k
        v.requires_grad = any(tp in name.split(".")[0] for tp in train_prefixes)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    logger.info(f"trainable params: {n_train:,} / {n_total:,}")
    if n_train == 0:
        raise RuntimeError("no trainable parameters: check train_prefixes / strip_prefix")
    params, _ = tta.collect_params(model)
    optimizer = optim.Adam(params, lr=opt.lr, betas=opt.betas)
    # NB: the original passes logger as the 4th positional argument, which is SRTTA's `fisher` slot.
    # Reproduced exactly for fidelity.
    return tta.SRTTA(opt, model, optimizer, logger)


# ----------------------------------------------------------------------------- main
def main(load_model, train_prefixes, strip_prefix="", default_ckpt=None):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--input_path", required=True)
    p.add_argument("--output_path", required=True, type=Path)
    p.add_argument("--ckpt", default=default_ckpt, type=Path)
    p.add_argument("--no_adapt", action="store_true", help="skip adaptation (restore with the original model)")
    p.add_argument("--train_prefixes", nargs="+", default=None, help="override the adapter's trainable prefixes")
    p.add_argument("--ema_decay", type=float, default=None,
                   help="override the teacher's EMA decay (DCTTA code default 0.45; paper reports 0.95; 1.0 = frozen teacher)")
    p.add_argument("--probe_every", type=int, default=0,
                   help="every N adaptation steps, log the mean RGB of student/teacher output on a fixed image (0 = off)")
    args, rest = p.parse_known_args()
    opt = dctta_parser.parse_args(rest)       # DCTTA hyperparameters: --lr, --iterations, --patch_size, ...
    train_prefixes = args.train_prefixes or train_prefixes

    args.output_path.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                        handlers=[logging.FileHandler(args.output_path / "dctta.log", mode="w"),
                                  logging.StreamHandler()])
    logger = logging.getLogger("dctta")
    logger.info(f"device={DEVICE}  lr={opt.lr}  iterations={opt.iterations}  patch={opt.patch_size}  "
                f"no_adapt={args.no_adapt}  train_prefixes={train_prefixes}  args={vars(args)}")

    set_seed(23)                                                    # as in the original main()

    paths, root = list_inputs(args.input_path)
    rels = [p.absolute().relative_to(root) for p in paths]
    names = ["__".join(r.parts) for r in rels]                      # flat unique names for DCTTA's internals
    logger.info(f"{len(paths)} images (root: {root})")

    dataset = AdaptDataset(paths, names, opt.patch_size)
    loader = DataLoader(dataset, batch_size=opt.batch_size, pin_memory=True,
                        shuffle=True, drop_last=True, num_workers=0)

    model = load_model(args)                                        # model-specific
    _origin = deepcopy(model)                                       # kept for parity with the original (unused)
    model = model.to(DEVICE)
    tta_model = setup_tta(opt, model, train_prefixes, strip_prefix, logger)
    if args.ema_decay is not None:
        tta_model.E_decay = args.ema_decay        # teacher <- decay * teacher + (1 - decay) * student, each step
    logger.info(f"teacher EMA decay: {tta_model.E_decay}")
    degeneration_model = Degradation(opt).to(DEVICE)

    # optional diagnostic: track how the student's (and EMA teacher's) colour drifts during adaptation
    probe = load_full(paths[0]).to(DEVICE) if args.probe_every else None

    def log_probe(step):
        with torch.no_grad():
            for label, net in (("student", tta_model.model), ("teacher", getattr(tta_model, "model_teacher", None))):
                if net is None:
                    continue
                rgb = net(probe).clamp(0, 1).mean(dim=(0, 2, 3)) * 255
                logger.info(f"probe step {step:4d} {label}: R={rgb[0]:6.1f} G={rgb[1]:6.1f} B={rgb[2]:6.1f}")

    if not args.no_adapt:
        if opt.compute_fisher:
            logger.info("computing parameter importance (fisher)")
            tta_model.compute_fisher(loader)
        if probe is not None:
            log_probe(0)
        for step, (de_id, lq, _) in enumerate(tqdm(loader, desc="adapting"), start=1):
            tta_model(loader, lq.to(DEVICE), de_id, degeneration_model)
            if probe is not None and step % args.probe_every == 0:
                log_probe(step)

    # restore every input with the adapted (or original) model and save in the runners' layout
    tta_model.model.eval()
    with torch.no_grad():
        for path, rel in tqdm(list(zip(paths, rels)), desc="restoring"):
            x = load_full(path).to(DEVICE)
            out = tta_model.model(x).clamp(0, 1)
            arr = (out[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
            out_file = args.output_path / rel.with_suffix(".png")
            out_file.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr).save(out_file)
    logger.info(f"saved {len(paths)} images to {args.output_path}")