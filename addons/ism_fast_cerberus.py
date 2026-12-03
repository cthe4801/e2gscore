"""
ism_fast_cerberus.py -- cached ISM for Cerberus (backend_cerberus), registered into ism_fast at import.

    import cerberus_register, ism_fast, ism_fast_cerberus; ism_fast.install()      # score.py does this unless --full-ism

Cerberus reads the sequence through convolutions and pooling (ConvDNA and ConvTower, to 32 bp positions) and then through
eight Hydra blocks, state-space layers that carry information across the whole window in both directions. So, per gene
window, replicate and augmentation:
  1. the wild type's convolutions run once and their output is cached;
  2. each shuffle re-runs the convolutions on its own stretch and splices the positions it can change into a copy of the
     cache, as ism_fast does for the other models (tests/test_ism_fast_cerberus.py measures how far the convolutions
     read);
  3. the Hydra blocks run in full for every shuffle, since a change anywhere reaches every position, and the head runs
     on the readout's bins and tracks alone.
The time saved is therefore the convolutions' share of a forward pass, less than in a model whose transformer is the
smaller part.
"""
from __future__ import annotations

import numpy as np

import ism_fast
import registry as R
from ism_fast import Readout, _check_edit, _run_batched, batch_size, patch_spans

BIN = 32                                                              # bp per position after ConvTower


class CerberusISMSession:
    """backend_cerberus.CerberusBackend: the convolutions cached; the Hydra blocks on the batch; the head on the
    readout."""

    def __init__(self, backend, x, r, scalar):
        backend._select(r)
        self.b, self.m, self.torch = backend, backend.model, backend._torch
        self.L, self.x = int(x.shape[0]), x
        self.bins = np.asarray(sorted(set(int(v) for v in scalar.bins)), dtype=np.int64)
        self.tracks = tuple(int(t) for t in scalar.tracks)
        if not set(self.tracks) <= set(backend._narrow):
            raise AssertionError("the readout reads tracks the backend was not built for")
        with self.torch.no_grad():
            self.tok = self._encode(backend._tensor(x))                # (1, C, L / 32)

    def _encode(self, t):
        """ConvDNA and ConvTower, as `CerberusBackend._embs` runs them without a gradient."""
        for blk in self.m.trunk:
            blk.grad_checkpoint = False
        return self.m.trunk[1](self.m.trunk[0](t, 0), 0)[0]

    def _decode(self, tok):
        """The Hydra blocks over the whole window, then the head on the readout's bins and tracks: one Readout each."""
        torch, b = self.torch, self.b
        idx = torch.as_tensor(self.bins + b.meta.crop_bins, dtype=torch.long, device=b.device)
        tt = torch.as_tensor(self.tracks, dtype=torch.long, device=b.device)
        z = self.m.trunk[2](tok).index_select(2, idx)
        out = b._head(z, tt).cpu().numpy()                             # (B, |tracks|, |bins|)
        res = []
        for k in range(out.shape[0]):
            y = Readout(self.bins, b.meta.n_bins, self.tracks)
            for j, tr in enumerate(self.tracks):
                y.put(tr, self.bins, out[k, j])
            res.append(y)
        return res

    def wt(self):
        with self.torch.no_grad():
            return self._decode(self.tok)[0]

    def variants(self, xs, p, q):
        _check_edit(self.x, xs, p, q)
        (u, v), (a, b) = patch_spans(p, q, self.L)
        torch, dev = self.torch, self.b.device

        def run(chunk):
            with torch.no_grad():
                h = torch.stack([torch.from_numpy(np.ascontiguousarray(xj[u:v].T, dtype=np.float32))
                                 for xj in chunk]).to(dev, self.tok.dtype)
                pt = self._encode(h)
                tok = self.tok.expand(len(chunk), -1, -1).clone()
                tok[:, :, a // BIN:b // BIN] = pt[:, :, (a - u) // BIN:(b - u) // BIN]
                return self._decode(tok)
        return _run_batched(run, list(xs), batch_size("cerberus", dev, len(xs)))

    def close(self):
        self.tok = None


R.put(ism_fast.SESSIONS, "CerberusBackend", CerberusISMSession, "ism_fast.SESSIONS")
