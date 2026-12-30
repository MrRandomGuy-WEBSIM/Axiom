"""UTF-8 byte-level tokeniser with fixed vocabulary; no external downloads required."""
from __future__ import annotations

PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
VOCAB_SIZE = 259


class ByteTokeniser:
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = list(text.encode("utf-8"))
        if add_special_tokens:
            return [BOS_ID, *ids, EOS_ID]
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        byte_values = []
        for token_id in ids:
            if 0 <= int(token_id) <= 255:
                byte_values.append(int(token_id))
            elif not skip_special_tokens and token_id in (PAD_ID, BOS_ID, EOS_ID):
                continue
        return bytes(byte_values).decode("utf-8", errors="replace")
