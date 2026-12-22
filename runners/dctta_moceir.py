"""DCTTA + MoCE-IR, using the original MoCE-IR repo (models/MoCE-IR).

Run via the pixi task (cwd = models/MoCE-IR, PYTHONPATH = "src:../.."):
  pixi run -e dctta-moceir run-dctta-moceir --input_path <glob or .txt list> --output_path <folder>
"""
import torch
from dctta_common import main

# Closest match to DCTTA's PromptIR rule (prompt + encoder + decoder):
#   PromptIR's prompt blocks  ->  MoCE-IR's freq_embed (frequency prior that guides expert routing)
#   PromptIR's encoder/decoder levels  ->  MoCE-IR's enc / dec (which contain the expert layers)
# Left frozen, as for PromptIR: patch_embed, latent, refinement, output.
TRAIN_PREFIXES = ["freq_embed", "enc", "dec"]


def load_model(args):
    # Architecture settings come from MoCE-IR's own options.py (MoCE_IR defaults), exactly as its
    # test.py builds PLTestModel, so they always match the checkpoint.
    from net.moce_ir import MoCEIR  # resolves to models/MoCE-IR/src/net/moce_ir.py
    from options import (  # resolves to models/MoCE-IR/src/options.py
        base_parser,
        moce_ir,
    )
    o = moce_ir(base_parser()).parse_args(["--model", "MoCE_IR"])
    model = MoCEIR(
        dim=o.dim,
        num_blocks=o.num_blocks,
        num_dec_blocks=o.num_dec_blocks,
        levels=len(o.num_blocks),
        heads=o.heads,
        num_refinement_blocks=o.num_refinement_blocks,
        topk=o.topk,
        num_experts=o.num_exp_blocks,
        rank=o.latent_dim,
        with_complexity=o.with_complexity,
        depth_type=o.depth_type,
        stage_depth=o.stage_depth,
        rank_type=o.rank_type,
        complexity_scale=o.complexity_scale,
    )
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]
    sd = {(k.removeprefix("net.")): v for k, v in sd.items()}   # strip Lightning's "net."
    model.load_state_dict(sd, strict=True)
    return model


if __name__ == "__main__":
    main(load_model, TRAIN_PREFIXES, strip_prefix="", default_ckpt="ckpt/MoCE_IR_AIO3/last.ckpt")