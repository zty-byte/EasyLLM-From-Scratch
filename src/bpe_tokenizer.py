"""Minimal byte-level BPE tokenizer compatible with vocab.json (hex) and merge.txt."""
import ast
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
import regex as re

# Standard GPT-2 byte-level pre-tokenization pattern.
GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
_WORD_RE = re.compile(GPT2_SPLIT_PATTERN)


class Tokenizer:
    """Byte-level BPE encoder/decoder with special-token preservation."""

    def __init__(
        self,
        vocab: dict[int, bytes] | None = None,
        merges: list[tuple[bytes, bytes]] | None = None,
        special_tokens: list[str] | None = None,
    ):
        self.vocab: dict[int, bytes] = dict(vocab) if vocab is not None else {}
        self.byte_to_id: dict[bytes, int] = {b: i for i, b in self.vocab.items()}
        self.merges: list[tuple[bytes, bytes]] = list(merges) if merges is not None else []
        self.ranks: dict[tuple[bytes, bytes], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self.special_tokens: list[str] = []
        self._special_re: re.Pattern | None = None
        self._set_special_tokens(special_tokens)

    def _set_special_tokens(self, special_tokens: list[str] | None) -> None:
        self.special_tokens = list(special_tokens) if special_tokens else []
        if self.special_tokens:
            ordered = sorted(self.special_tokens, key=len, reverse=True)
            self._special_re = re.compile("(" + "|".join(re.escape(tok) for tok in ordered) + ")")
        else:
            self._special_re = None

    def from_files(
        self,
        vocab_filepath: str | Path,
        merges_filepath: str | Path,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        """Load hex-encoded vocab.json and Python-literal merge.txt files."""
        vocab_path = Path(vocab_filepath)
        merges_path = Path(merges_filepath)
        raw_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        self.vocab = {int(k): bytes.fromhex(v) for k, v in raw_vocab.items()}
        self.byte_to_id = {b: i for i, b in self.vocab.items()}

        merges: list[tuple[bytes, bytes]] = []
        for line in merges_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                left, right = ast.literal_eval(line)
                merges.append((bytes(left), bytes(right)))
        self.merges = merges
        self.ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        if special_tokens is not None:
            self._set_special_tokens(special_tokens)
        return self

    def _encode_piece(self, piece: bytes) -> list[int]:
        tokens = [piece[i : i + 1] for i in range(len(piece))]
        while len(tokens) > 1:
            best_pair = None
            best_rank = None
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                rank = self.ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            merged = best_pair[0] + best_pair[1]
            if merged not in self.byte_to_id:
                break
            updated: list[bytes] = []
            i = 0
            n = len(tokens)
            while i < n:
                if i + 1 < n and tokens[i] == best_pair[0] and tokens[i + 1] == best_pair[1]:
                    updated.append(merged)
                    i += 2
                else:
                    updated.append(tokens[i])
                    i += 1
            tokens = updated
        return [self.byte_to_id[tok] for tok in tokens]

    def encode(self, text: str) -> list[int]:
        """Encode UTF-8 text into BPE token IDs."""
        if not text:
            return []
        segments = self._special_re.split(text) if self._special_re is not None else [text]
        special_set = set(self.special_tokens)
        ids: list[int] = []
        for seg in segments:
            if not seg:
                continue
            if seg in special_set:
                ids.append(self.byte_to_id[seg.encode("utf-8")])
                continue
            for match in _WORD_RE.finditer(seg):
                ids.extend(self._encode_piece(match.group(0).encode("utf-8")))
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """Stream token IDs from an iterable of text chunks."""
        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: Iterable[int]) -> str:
        """Decode token IDs back into a UTF-8 string."""
        raw = b"".join(self.vocab[int(i)] for i in ids)
        return raw.decode("utf-8", errors="replace")
