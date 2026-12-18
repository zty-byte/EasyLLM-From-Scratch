"""Request-local incremental inference for the bundled Easy-LLM checkpoints."""
import weakref
import torch
from torch.nn import functional as F


class LayerKV:
    def __init__(self, state, k, v):
        self.state, self.k, self.v = weakref.proxy(state), k, v

    def attend(self, q, k, v):
        # K already carries the RoPE rotation at its absolute position.
        s = self.state
        q, k, v = [t.transpose(1, 2) for t in (q, k, v)]
        if s.capturing:
            # Static tensor shapes and addresses. Position and mask live on GPU.
            self.k.index_copy_(2, s.pos, k)
            self.v.index_copy_(2, s.pos, v)
            return F.scaled_dot_product_attention(q, self.k, self.v, attn_mask=s.mask)
        start = s.length
        end = start + q.size(2)
        self.k[:, :, start:end].copy_(k)
        self.v[:, :, start:end].copy_(v)
        if start == 0:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        # A single query at the right edge sees ALL keys, including itself.
        return F.scaled_dot_product_attention(q, self.k[:, :, :end], self.v[:, :, :end])


class KVCache:
    """One model, one batch. prefill resets; step accepts exactly one new ID per row."""
    @torch.inference_mode()
    def __init__(self, model, batch=1, graph=False):
        if model.training or model.kernels is not None or model.c.bigram:
            raise ValueError('Use an eval model without training kernels or bigram embeddings')
        w, c = model.embed.weight, model.c
        self.model, self.batch, self.length = model, batch, 0
        self.capturing = False
        self.graph = None
        self.storage = w.new_zeros((c.layers, 2, batch, c.heads, c.length, c.dim))
        self.layers = [LayerKV(self, k, v) for k, v in self.storage]
        if graph:
            if not w.is_cuda:
                raise ValueError('CUDA graph requires a CUDA model')
            with torch.cuda.device(w.device):
                self._capture(w.device)

    def _capture(self, device):
        self.token = torch.zeros(self.batch, 1, dtype=torch.long, device=device)
        self.pos = torch.zeros(1, dtype=torch.long, device=device)
        # CUDA graph references the original allocation on every replay.
        self.indices = torch.arange(self.model.c.length, device=device)
        self.capturing = True
        def one():
            self.mask = (self.indices <= self.pos).view(1, 1, 1, -1)
            self.tables = tuple(t.index_select(0, self.pos) for t in (self.model.cos, self.model.sin))
            return self._logits(self.token)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                one()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = one()
        self.capturing = False

    def _logits(self, ids):
        return self.model.head(self.model.features(ids, self)[:, -1, :])

    @torch.inference_mode()
    def prefill(self, ids):
        if ids.ndim != 2 or ids.size(0) != self.batch or not 1 <= ids.size(1) <= self.model.c.length:
            raise ValueError('Invalid prompt shape or length')
        self.length = 0
        self.tables = (self.model.cos, self.model.sin)
        result = self._logits(ids)
        self.length = ids.size(1)
        return result

    @torch.inference_mode()
    def step(self, ids):
        if ids.shape != (self.batch, 1) or not 0 < self.length < self.model.c.length:
            raise ValueError('Expected one token per row after prefill, within the context limit')
        if self.graph is None:
            self.tables = (self.model.cos[self.length:], self.model.sin[self.length:])
            result = self._logits(ids)
        else:
            self.token.copy_(ids)
            self.pos.fill_(self.length)
            self.graph.replay()
            result = self.output.clone()
        self.length += 1
        return result

    def next_logits(self, window):
        """Call with successive prefixes from one request. Start a new request with prefill."""
        if self.length == 0:
            return self.prefill(window)
        if self.length == self.model.c.length:
            # Sliding drops the oldest token. Retained hidden states depend on
            # that token, so recompute to match the original cropped model.
            return self.model.head(self.model.features(window[:, -self.length:])[:, -1, :])
        if window.size(1) != self.length + 1:
            raise ValueError('Nonconsecutive prefix. Reset with prefill().')
        return self.step(window[:, -1:])
