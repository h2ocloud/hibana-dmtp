"""Tokenizer for the pinned snapshot, via the `tokenizers` library (no transformers)."""

from __future__ import annotations

import json
import secrets
from pathlib import Path

from tokenizers import Tokenizer


class SnapshotTokenizer:
    def __init__(self, snap: Path, text_tokens: tuple[str, ...] = ()):
        """`text_tokens`: added tokens that decode as text even where the vocabulary marks them special (Qwen4's
        tokenizer-compat marks <think> and <tool_call> special, which the Qwen3.8 vocabularies do not, so a decode that
        skips special tokens dropped the tags the reply parsers split on)."""
        self._tok = Tokenizer.from_file(str(snap / "tokenizer.json"))
        if text_tokens:
            spec = json.loads(self._tok.to_str())
            for t in spec["added_tokens"]:
                if t["content"] in text_tokens:
                    t["special"] = False
            self._tok = Tokenizer.from_str(json.dumps(spec))

    def encode(self, text: str) -> list[int]:
        # The chat template already carries every special token, so never add any.
        return self._tok.encode(text, add_special_tokens=False).ids

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """`encode`, and each token's (start, end) character span in `text`."""
        enc = self._tok.encode(text, add_special_tokens=False)
        return enc.ids, enc.offsets

    def without_specials(self, ids: set[int]) -> SnapshotTokenizer:
        """This tokenizer with the added tokens `ids` matched in text no more: their strings encode as text."""
        spec = json.loads(self._tok.to_str())
        # keep each entry, with content no text holds: dropping one renumbers the added tokens after it. Random, since
        # the renamed entry still matches: a request that knew it could write the hidden token.
        for t in spec["added_tokens"]:
            if t["id"] in ids:
                t["content"] = f"\x00hibana-unmatched-{secrets.token_hex(16)}\x00"
        out = SnapshotTokenizer.__new__(SnapshotTokenizer)
        out._tok = Tokenizer.from_str(json.dumps(spec))
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)
