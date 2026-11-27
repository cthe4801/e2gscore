"""
ism_fast_ntv3.py -- cached ISM for NTv3 (backend_ntv3), registered into ism_fast at import.

    import ntv3_register, ism_fast, ism_fast_ntv3; ism_fast.install()      # score.py --cached-ism does this

ism_fast has sessions for Enformer, Borzoi/Flashzoi and AlphaGenome; this adds NTv3's.

WHERE THE TIME GOES (RTX 6000 Ada, fp32, one 1 Mb window): backend_ntv3.forward = 4.8 s, of which the
encoder (1 bp stem + 6 blocks, run in 16 tiles of 64 kb with a 2,048 bp halo) is 2.65 s, the transformer tower
0.77 s and the decoder over the whole 393,216 bp output (24 regions) about 1.4 s. A shuffle changes 2 kb.

WHAT THIS DOES, AND WHY THE DRAWS ARE THE ORIGINAL LOOP'S TO THE BIT. Unlike ism_fast's other sessions it does not
re-encode a patch of its own geometry; it reuses the backend's own computation units, so every number that reaches
the readout is computed by the same calls on the same inputs as `backend_ntv3.forward` computes it:
  1. the wild type is encoded once with `NTv3Engine.encode_tiled`, keeping the U-Net skips only for the decoder
     regions that hold a readout position: the regions of the plan the full forward makes (`plan_regions` over all
     393,216 output positions), not a plan of the readout alone, which would change region boundaries;
  2. a shuffle of [p, q) changes the input of exactly the encoder tiles whose input span [s - halo, e + halo)
     meets [p, q); those tiles are re-run with encode_tiled's own slicing and copied into a copy of the cache
     exactly as encode_tiled copies them. Every other tile's input, and so its output, is the wild type's;
  3. the tower runs on the whole spliced trunk input, one shuffle at a time (no batching, which would change the
     matmul shapes and so the summation order);
  4. the kept regions are decoded with `decode_region`, the head applied at every position of each region as in the
     full forward, and only the readout rows are kept (the scalar reads nothing else; `ism_fast._sparse` makes any
     other read NaN).
So the arithmetic is the full forward's minus the work whose output the readout never reads. Equality holds as far
as the GPU kernels are deterministic for identical calls; tests/weights/check_ism_fast_ntv3.py measures it against the
original loop (and the original loop against itself) on real genes.
"""
from __future__ import annotations

import numpy as np

import ism_fast
import registry as R
from ism_fast import ALIGN, _check_edit, _sparse
from regions import plan_regions


class NTv3ISMSession:
    """backend_ntv3.NTv3Backend: encoder tiles cached, the tower per shuffle, the decoder over the readout's regions."""

    def __init__(self, backend, x, r, scalar):
        backend._check_replicate(r)
        self.b, self.eng, self.torch = backend, backend.engine, backend._torch
        self.L, self.x = int(x.shape[0]), x
        meta = backend.meta
        self.lower, self.n_mask = backend._case_for(x, allow_edits=False)   # the noted window's soft mask
        self.bins = np.asarray(sorted(set(int(v) for v in scalar.bins)), dtype=np.int64)
        self.tracks = tuple(int(t) for t in scalar.tracks)
        if not self.bins.size or not self.tracks:
            raise AssertionError("the gene scalar advertised no readout bins or no tracks")
        if max(self.tracks) >= len(backend.track_ids):
            raise AssertionError("the readout reads a track the backend did not keep")
        want = self.bins + meta.crop_bins                                   # window positions
        self.regions, self.rows = [], []
        # the plan backend_ntv3's forward makes (all output positions, the regions module's halo and length)
        for reg in plan_regions(meta.crop_bins + np.arange(meta.n_bins), self.L):
            hit = np.isin(reg[4], want)
            if hit.any():
                self.regions.append(reg)
                self.rows.append((np.flatnonzero(hit), reg[4][hit] - meta.crop_bins))
        eng = self.eng
        self.tiles = []
        for s in range(0, self.L, eng.tile_a):                              # encode_tiled's tiles, exactly
            e = min(self.L, s + eng.tile_a)
            self.tiles.append((s, e, max(0, s - eng.enc_halo), min(self.L, e + eng.enc_halo)))
        self.skip_dev = "cpu" if eng.skips_on_host else eng.device
        with self.torch.no_grad():
            self.trunk_in, self.skips = eng.encode_tiled(x, self.lower, self.n_mask, self.regions)

    def _decode(self, trunk, skips):
        eng, b = self.eng, self.b
        cols = {t: np.full(b.meta.n_bins, np.nan, dtype=np.float64) for t in self.tracks}
        for (a, bb, _lo, _hi, pos), buf, (hit, out_bins) in zip(self.regions, skips, self.rows):
            y = eng.decode_region(trunk[:, a // ALIGN:bb // ALIGN], eng._sk(buf), eng._idx(pos, a))
            y = y[self.torch.as_tensor(hit, device=y.device)].cpu().numpy()
            for t in self.tracks:
                cols[t][out_bins] = y[:, t]
        return _sparse(cols, b.meta.n_bins)

    def wt(self):
        with self.torch.no_grad():
            out = self._decode(self.eng.tower(self.trunk_in), self.skips)
        self.b.n_forward += 1
        return out

    def variants(self, xs, p, q):
        _check_edit(self.x, xs, p, q)
        torch, eng = self.torch, self.eng
        touched = [t for t in self.tiles if t[2] < q and p < t[3]]
        if not touched:
            raise AssertionError(f"edit [{p}, {q}) meets no encoder tile")
        dirty = [i for i, (a, bb, *_r) in enumerate(self.regions) if any(max(a, s) < min(bb, e) for s, e, _u, _v in touched)]
        out = []
        for xj in xs:
            with torch.no_grad():
                trunk_in = self.trunk_in.clone()
                skips = [({k: t.clone() for k, t in buf.items()} if i in dirty else buf)
                         for i, buf in enumerate(self.skips)]
                for s, e, u, v in touched:                                  # encode_tiled's body, for these tiles
                    xt = torch.as_tensor(np.ascontiguousarray(xj[u:v]), dtype=eng.dtype, device=eng.device).unsqueeze(0)
                    tr, lv = eng.encode(eng.embed(xt, self.lower[u:v], self.n_mask[u:v]))
                    trunk_in[:, s // ALIGN:e // ALIGN] = tr[:, (s - u) // ALIGN:(e - u) // ALIGN]
                    for (a, bb, _lo, _hi, _p), buf in zip(self.regions, skips):
                        lo, hi = max(a, s), min(bb, e)
                        if lo < hi:
                            for k, t in lv.items():
                                buf[k][:, (lo - a) // k:(hi - a) // k] = t[:, (lo - u) // k:(hi - u) // k].to(self.skip_dev)
                    del tr, lv, xt
                out.append(self._decode(eng.tower(trunk_in), skips))
            ism_fast.STATS["batches"] += 1
            ism_fast.STATS["ntv3_tiles_reencoded"] = ism_fast.STATS.get("ntv3_tiles_reencoded", 0) + len(touched)
            ism_fast.STATS["ntv3_skips_rewritten"] = ism_fast.STATS.get("ntv3_skips_rewritten", 0) + (1 if dirty else 0)
            self.b.n_forward += 1
        return out

    def close(self):
        self.trunk_in = self.skips = None


R.put(ism_fast.SESSIONS, "NTv3Backend", NTv3ISMSession, "ism_fast.SESSIONS")
