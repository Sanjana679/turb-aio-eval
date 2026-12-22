"""DCTTA + AdaIR, using the original AdaIR repo (models/AdaIR).

Run via the pixi task (cwd = models/AdaIR, PYTHONPATH = ".:../.."):
  pixi run -e dctta run-dctta-adair --input_path <glob or .txt list> --output_path <folder>
"""
import torch
from dctta_common import main

# Closest match to DCTTA's PromptIR rule (prompt + encoder + decoder):
#   PromptIR's prompt blocks  ->  AdaIR's frequency modules fre1-3 (its degradation-adaptive components)
#   encoder_level1-3 / decoder_level1-3 as in PromptIR.
# Left frozen, as for PromptIR: patch_embed, down/up samplers, latent, reduce_chan_*, refinement, output.
TRAIN_PREFIXES = ["fre", "encoder", "decoder"]


def load_model(args):
    from net.model import AdaIR  # resolves to models/AdaIR/net/model.py
    model = AdaIR(decoder=True)
    sd = torch.load(args.ckpt, map_location="cpu")["state_dict"]
    sd = {(k.removeprefix("net.")): v for k, v in sd.items()}   # strip Lightning's "net."
    model.load_state_dict(sd, strict=True)
    return model


if __name__ == "__main__":
    main(load_model, TRAIN_PREFIXES, strip_prefix="", default_ckpt="ckpt/adair3d.ckpt")