"""DCTTA + PromptIR, using the original PromptIR repo (models/PromptIR).

Run via the pixi task (cwd = models/PromptIR, PYTHONPATH = ".:../.."):
  pixi run -e dctta run-dctta-promptir --input_path <glob or .txt list> --output_path <folder>
"""
import torch
from dctta_common import main

# Same rule as DCTTA's configure_model for PromptIR: update prompt, encoder and decoder modules.
TRAIN_PREFIXES = ["prompt", "encoder", "decoder"]


def load_model(args):
    from net.model import PromptIR  # resolves to models/PromptIR/net/model.py
    model = PromptIR(decoder=True)
    sd = torch.load(args.ckpt, map_location="cpu")["state_dict"]
    sd = {(k.removeprefix("net.")): v for k, v in sd.items()}   # strip Lightning's "net."
    model.load_state_dict(sd, strict=True)
    return model


if __name__ == "__main__":
    main(load_model, TRAIN_PREFIXES, strip_prefix="", default_ckpt="ckpt/model.ckpt")