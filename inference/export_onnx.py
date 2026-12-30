"""Export a trained Axiom checkpoint for non-Python inference."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model.transformer import AxiomTransformer
from tokeniser.tokeniser import VOCAB_SIZE

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "axiom.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "runtime" / "axiom.onnx")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise SystemExit(f"Checkpoint not found: {args.checkpoint}")

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = saved["config"]
    model = AxiomTransformer(
        vocab_size=VOCAB_SIZE,
        context_length=config["context_length"],
        embedding_dim=config["embedding_dim"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        dropout=0.0,
    )
    model.load_state_dict(saved["model"])
    model.eval()

    sample = torch.zeros((1, min(8, config["context_length"])), dtype=torch.long)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (sample,),
        str(args.output),
        input_names=["token_ids"],
        output_names=["logits"],
        dynamic_axes={
            "token_ids": {0: "batch", 1: "sequence"},
            "logits": {0: "batch", 1: "sequence"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Exported ONNX model to: {args.output}")
    print(f"Context length: {config['context_length']}")


if __name__ == "__main__":
    main()
