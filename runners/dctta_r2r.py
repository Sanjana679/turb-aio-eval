"""DCTTA + R2R, using the original R2R repo (models/R2R).

Run via the pixi task (cwd = models/R2R, PYTHONPATH = ".:../.."):
  pixi run -e dctta-r2r run-dctta-r2r --input_path <glob or .txt list> --output_path <folder>
"""
from dctta_common import main
from torch import nn

PROMPT_DIR = "ckpt/save_prompts_3D/"     # R2R's saved prompt bank (relative to models/R2R)

# Closest match to DCTTA's PromptIR rule (prompt + encoder + decoder). Matching is by substring on the
# first name component (as in DCTTA), so "encoder" also matches mem_encoder.
#   trainable: encoder, mem_encoder, decoder, and the retrieval/fusion path that injects retrieved
#              degradation prompts (key_proj, key_comp, value_proj, value_comp, fuse_gate)
#   frozen:    intro, ending (stem/head, as PromptIR's patch_embed/output) and dm (the degradation memory)
TRAIN_PREFIXES = ["encoder", "decoder", "key_", "value_", "fuse_gate"]


class R2RForDCTTA(nn.Module):
    """DCTTA calls model(x) and expects an image tensor; R2R needs interact_label and returns a list."""

    def __init__(self, r2r):
        super().__init__()
        self.r2r = r2r

    def forward(self, x, *unused):
        # tta.py calls self.model(x, text_code) with text_code=None (PromptIR/AdaIR/MoCE-IR absorb it as an
        # optional second argument); accept and ignore it here.
        out = self.r2r(x, interact_label=None)
        return out[-1] if isinstance(out, (list, tuple)) else out


def load_model(args):
    from net.model_3D import R2RLocal  # resolves to models/R2R/net/model_3D.py
    ckpt_dir = str(args.ckpt).rstrip("/") + "/"      # R2RTest builds ckpt_path + prompts_name + ".ckpt"
    r2r = R2RLocal(ckpt_path=ckpt_dir, prompts_path=PROMPT_DIR, prompts_name="last")
    return R2RForDCTTA(r2r)


if __name__ == "__main__":
    # parameter names look like r2r.net.encoder...; strip the wrapper so matching sees "encoder"
    main(load_model, TRAIN_PREFIXES, strip_prefix="r2r.net.", default_ckpt="ckpt/train_ckpt_3D_f/")