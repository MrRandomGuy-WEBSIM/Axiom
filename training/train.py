"""Train Axiom from a local plain-text corpus."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from model.transformer import AxiomTransformer
from tokeniser.tokeniser import ByteTokeniser, VOCAB_SIZE

ROOT = Path(__file__).resolve().parents[1]


def load_config():
    return json.loads((ROOT / "config" / "model.json").read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "training" / "data.txt"))
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.is_file():
        raise SystemExit(f"Training text not found: {data_path}\nCreate training/data.txt and add your own plain-text corpus.")
    config = load_config()
    tokeniser = ByteTokeniser()
    text = data_path.read_text(encoding="utf-8")
    tokens = torch.tensor(tokeniser.encode(text), dtype=torch.long)
    context = config["context_length"]
    if len(tokens) <= context:
        raise SystemExit(f"Corpus is too short. Need more than {context} tokens; found {len(tokens)}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AxiomTransformer(
        vocab_size=VOCAB_SIZE,
        context_length=context,
        embedding_dim=config["embedding_dim"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    ).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    batch_size = config["batch_size"]
    epochs = args.epochs or config["epochs"]

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(tokens) - context - 1)
        total_loss = 0.0
        steps = 0
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            if len(indices) == 0:
                continue
            x = torch.stack([tokens[i:i + context] for i in indices]).to(device)
            y = torch.stack([tokens[i + 1:i + context + 1] for i in indices]).to(device)
            optimiser.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            total_loss += loss.item()
            steps += 1
        print(f"Epoch {epoch + 1}/{epochs} - loss: {total_loss / max(steps, 1):.4f}")

    checkpoint_dir = ROOT / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "config": config}, checkpoint_dir / "axiom.pt")
    print(f"Saved checkpoint to {checkpoint_dir / 'axiom.pt'}")


if __name__ == "__main__":
    main()
