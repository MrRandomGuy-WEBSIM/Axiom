"""Load a trained Axiom checkpoint and generate text."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from model.transformer import AxiomTransformer
from tokeniser.tokeniser import ByteTokeniser, VOCAB_SIZE, BOS_ID, EOS_ID

ROOT = Path(__file__).resolve().parents[1]


class AxiomGenerator:
    def __init__(self, checkpoint: Path | None = None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = checkpoint or ROOT / "checkpoints" / "axiom.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError("No trained checkpoint found. Train Axiom first with: python -m training.train")
        saved = torch.load(checkpoint, map_location=self.device, weights_only=False)
        config = saved["config"]
        self.model = AxiomTransformer(
            vocab_size=VOCAB_SIZE,
            context_length=config["context_length"],
            embedding_dim=config["embedding_dim"],
            num_heads=config["num_heads"],
            num_layers=config["num_layers"],
            dropout=config["dropout"],
        ).to(self.device)
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        self.tokeniser = ByteTokeniser()
        self.context_length = config["context_length"]

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 160, temperature: float = 0.8) -> str:
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        ids = self.tokeniser.encode(prompt, add_special_tokens=False)
        if not ids:
            ids = [BOS_ID]
        tokens = torch.tensor([ids], dtype=torch.long, device=self.device)
        for _ in range(max_new_tokens):
            context = tokens[:, -self.context_length:]
            logits = self.model(context)[:, -1, :] / temperature
            logits[:, 256] = float("-inf")
            logits[:, BOS_ID] = float("-inf")
            next_id = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
            if next_id.item() == EOS_ID:
                break
            tokens = torch.cat((tokens, next_id), dim=1)
        return self.tokeniser.decode(tokens[0, len(ids):].tolist())
