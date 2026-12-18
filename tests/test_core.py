"""Offline CPU unit tests. No external downloads or model checkpoints required."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bpe_tokenizer import Tokenizer
from generate import sample
from kv_cache import KVCache
from model import Config, LanguageModel, load


torch.set_num_threads(2)


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.c = Config(width=64, hidden=128, layers=2, heads=4, length=16, vocab=257, tie=True)
        self.model = LanguageModel(self.c).eval()
        self.ids = torch.randint(0, 257, (2, 25))

    @torch.inference_mode()
    def test_checkpoint_export_and_reload_roundtrip(self):
        c = self.c
        exported = self.model.original_state()
        self.assertIn("embed.embed", exported)
        self.assertIn("final_norm.g", exported)
        self.assertIn("llm_head.w", exported)
        self.assertIn("transformerBlocks.0.mha.w_qkv.w", exported)
        self.assertIn("transformerBlocks.0.mha.rope.cos_table", exported)
        self.assertEqual(exported["transformerBlocks.0.mha.rope.cos_table"].shape, (c.length, c.dim // 2))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "exported.pt"
            torch.save(dict(model=exported, iter_num=3, config=vars(c)), path)
            reloaded = load(path, device="cpu")
            x = self.ids[:, :16]
            torch.testing.assert_close(reloaded(x), self.model(x))

    @torch.inference_mode()
    def test_interleaved_rope_equivalence(self):
        # Verify that permuting Q/K rows for interleaved RoPE preserves Q·K dot products.
        c = self.c
        b = self.model.blocks[0]
        x = torch.randn(2, 10, c.width)
        qkv = b.qkv(x).view(2, 10, 3, c.heads, c.dim)
        q, k, _ = qkv.unbind(2)
        co = self.model.cos[:10]
        si = self.model.sin[:10]

        # Half-split RoPE used in LanguageModel
        qa, qb = q.chunk(2, dim=-1)
        ka, kb = k.chunk(2, dim=-1)
        q_half = torch.cat((qa * co - qb * si, qb * co + qa * si), dim=-1)
        k_half = torch.cat((ka * co - kb * si, kb * co + ka * si), dim=-1)
        scores_half = torch.einsum("bthd,bshd->bhts", q_half, k_half)

        # Interleaved RoPE used in exported weights
        exported = self.model.original_state()
        w_q, w_k, _ = exported["transformerBlocks.0.mha.w_qkv.w"].chunk(3)
        q_int = (x @ w_q.T).view(2, 10, c.heads, c.dim // 2, 2)
        k_int = (x @ w_k.T).view(2, 10, c.heads, c.dim // 2, 2)
        q_rot = torch.stack(
            (q_int[..., 0] * co - q_int[..., 1] * si, q_int[..., 1] * co + q_int[..., 0] * si),
            dim=-1,
        ).flatten(-2)
        k_rot = torch.stack(
            (k_int[..., 0] * co - k_int[..., 1] * si, k_int[..., 1] * co + k_int[..., 0] * si),
            dim=-1,
        ).flatten(-2)
        scores_int = torch.einsum("bthd,bshd->bhts", q_rot, k_rot)

        torch.testing.assert_close(scores_int, scores_half, atol=1e-5, rtol=1e-5)

    @torch.inference_mode()
    def test_incremental_and_overflow(self):
        cache = KVCache(self.model, batch=2)
        for start in (1, 7, 16):
            for n in range(start, 26):
                window = self.ids[:, max(0, n - 16) : n]
                out = cache.prefill(window) if n == start else cache.next_logits(window)
                torch.testing.assert_close(self.model(window)[:, -1], out, atol=1e-5, rtol=1e-5)
        with self.assertRaises(ValueError):
            cache.step(self.ids[:, :1])

    def test_causality_and_gradients(self):
        x = self.ids[:, :16]
        y = x.clone()
        y[:, 8:] = 0
        m = self.model.train()
        torch.testing.assert_close(m(x)[:, :8], m(y)[:, :8])
        m(x).square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        with self.assertRaises(ValueError):
            KVCache(m)

    def test_greedy_kv_cache_parity(self):
        spec = (257, 16, [(self.model, [(0, 1.0)])], [dict(through=16, weights=[1.0])])
        args = (spec, [4, 9, 1], 21, 0.0, 1.0, "cpu", 1)
        self.assertEqual(sample(*args), sample(*args, kv_cache=True))

    def test_bpe_tokenizer_roundtrip_and_merges(self):
        vocab = {i: bytes([i]) for i in range(256)}
        vocab[256] = b"<|end_of_text|>"
        vocab[257] = b"fo"
        vocab[258] = b"fox"
        vocab[259] = b" f"
        merges = [(b"f", b"o"), (b"fo", b"x"), (b" ", b"f")]

        with tempfile.TemporaryDirectory() as tmp:
            vp = Path(tmp) / "vocab.json"
            mp = Path(tmp) / "merge.txt"
            vp.write_text(json.dumps({str(k): v.hex() for k, v in vocab.items()}), encoding="utf-8")
            mp.write_text("\n".join(repr(list(p)) for p in merges) + "\n", encoding="utf-8")

            tok = Tokenizer().from_files(vp, mp, ["<|end_of_text|>"])
            self.assertEqual(tok.vocab[256], b"<|end_of_text|>")
            self.assertEqual(tok.encode(""), [])

            # Merge priority: (f, o) has rank 0 < ( , f) rank 2, so " fox" -> [' ', 'fox']
            text = "fox fox<|end_of_text|>Hi!"
            ids = tok.encode(text)
            self.assertEqual(ids[0], 258)
            self.assertIn(256, ids)
            self.assertEqual(tok.decode(ids), text)
            self.assertEqual(list(tok.encode_iterable(["fox", "<|end_of_text|>"])), [258, 256])


if __name__ == "__main__":
    unittest.main()
