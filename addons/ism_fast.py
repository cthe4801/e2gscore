"""
ism_fast.py -- ISM with the wild type encoded once and each shuffle re-encoding only what it changes.

    import ism_fast; ism_fast.install()        # before score_eg.main(); score.py does this unless --full-ism

WHAT IS THE SAME. Every input and every output of `score_eg.ism_map`:
  * the inputs: the loop below is `score_eg._ism_map_in_frame` statement for statement -- lesion placement,
    clipping, the skip guard, the RNG (`stable_seed(seed, gene, enhancer, r, shift, rc)`) and the order in
    which `perturb` consumes it -- so every perturbed sequence is the same bytes (tests/test_ism_fast.py
    checks this against the original loop, sequence by sequence);
  * the outputs: the same model, the same fp32 policy (TF32 stays pinned off by the backends), the same
    readout (`gene_scalar_fn`), the same draws `d[j] = u_wt - scalar(y_j)`. They differ from a full forward
    only by floating-point summation order inside the re-encoded patch and the batched matmuls.

WHAT IS SAVED. A shuffle changes `ism_window` bases (2 kb) of a 196 kb / 524 kb / 1 Mb input. Each
model's encoder (Enformer stem + conv tower; Borzoi/Flashzoi conv tower + U-Net skips; AlphaGenome
DNA embedder + down blocks) is convolutions, pooling and fixed per-channel norms, so its output at a
position depends only on input within its receptive field (RF <= 640 bp for all three).
So, per (gene window, replicate, augmentation):
  1. the wild type is encoded ONCE and cached (trunk tokens + whatever skips the decoder reads);
  2. each shuffle of [p, q) re-encodes only [p - HALO, q + HALO), 128-bp aligned and clipped to the window
     (HALO = 4,096 bp >= 2 x RF), and splices the part whose receptive field lies inside that span --
     which contains every position the edit can change -- into a copy of the cache. The offset of the
     edit in the window differs pair by pair; the patch follows it, so exactly the changed region (plus
     its exact halo) is recomputed, never the rest;
  3. everything downstream of the encoder (transformer, decoder, heads) is global and is recomputed, for
     all P shuffles of an enhancer in one batch (OOM -> the batch is halved and retried);
  4. Borzoi/Flashzoi and AlphaGenome decode and run the head only over the readout's span (+ halo) and
     tracks, which the full forward computes everywhere and then discards.

NTv3 and Cerberus have their own sessions (ism_fast_ntv3.py, ism_fast_cerberus.py). Any other model needs none:
one whose backend defines `encode` and `decode` is cached by SplitSession, below, and one that does not, or a
multi-assay readout, runs the original loop unchanged. HALO_BP, RF_BP and
DEC_HALO_BP can be raised through SCORE_EG_ISM_* (a model with a wider field; raise SCORE_EG_ISM_HALO_BP with
SCORE_EG_ISM_RF_BP). Sizes that would splice or decode inexact values are refused when a run first uses them:
an RF_BP below the measured 640 bp, a HALO_BP whose margin beyond the spliced one is under RF_BP, a DEC_HALO_BP
under 128 bp (Borzoi's decoder reads 96 bp past its span).
"""
from __future__ import annotations

import math
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

import registry as R
import score_eg as S

HALO_BP = 4096                                                   # re-encode margin each side of the edit
RF_BP = 1024                                                     # spliced margin; >= measured RF (<= 640)
DEC_HALO_BP = 2048
ALIGN = 128                                                      # coarsest pooling stride, all three models


def check_sizes() -> None:
    """Read SCORE_EG_ISM_* and refuse sizes that would make the cached values inexact. The cached loop calls it, so a
    run without ISM never depends on them."""
    global HALO_BP, RF_BP, DEC_HALO_BP
    try:
        HALO_BP, RF_BP, DEC_HALO_BP = (int(os.environ.get("SCORE_EG_ISM_" + name, default)) for name, default in
                                       (("HALO_BP", 4096), ("RF_BP", 1024), ("DEC_HALO_BP", 2048)))
    except ValueError as exc:
        raise S.ConfigError(f"SCORE_EG_ISM_HALO_BP, SCORE_EG_ISM_RF_BP, SCORE_EG_ISM_DEC_HALO_BP: {exc}") from None
    if RF_BP < 640:
        raise S.ConfigError(f"SCORE_EG_ISM_RF_BP={RF_BP}: below the encoders' 640 bp receptive field the cached ISM "
                            "values are no longer the full forward's")
    if (HALO_BP - RF_BP) // ALIGN * ALIGN < RF_BP:      # patch_spans' condition, at every lesion offset
        raise S.ConfigError(f"SCORE_EG_ISM_HALO_BP={HALO_BP}: the re-encoded margin beyond the spliced one, on the "
                            f"{ALIGN} bp grid, must reach SCORE_EG_ISM_RF_BP={RF_BP}; raise them together")
    if DEC_HALO_BP < ALIGN:
        raise S.ConfigError(f"SCORE_EG_ISM_DEC_HALO_BP={DEC_HALO_BP}: below {ALIGN} bp Borzoi's decoder (k=3 "
                            "convolutions after each 2x upsampling) reads past the decoded span, so its values are not "
                            "the full forward's")


_ORIG = S._ism_map_in_frame
#: what this process did, for the manifest: per process, so a sharded run's merged manifest holds one shard's counts
STATS = {"sessions": 0, "variants": 0, "fallback": 0, "batches": 0, "oom_halvings": 0}


def _down(v: int, m: int = ALIGN) -> int:
    return (v // m) * m


def _up(v: int, m: int = ALIGN) -> int:
    return -(-v // m) * m


def patch_spans(p: int, q: int, L: int, halo: int = 0, rf: int = 0,
                align: int = ALIGN) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """(input span to re-encode, output span to splice), both `align`-aligned window coordinates.

    The spliced span covers every position the edit [p, q) can change ([p - RF, q + RF)), and lies at
    least RF inside the re-encoded span except where that span meets the real window edge (where the
    patch's zero padding IS the full forward's), so every spliced value is exact. `halo` and `rf` default to
    HALO_BP and RF_BP."""
    halo, rf = halo or HALO_BP, rf or RF_BP
    u, v = max(0, _down(p - halo, align)), min(L, _up(q + halo, align))
    a, b = max(0, _down(p - rf, align)), min(L, _up(q + rf, align))
    if not ((u == 0 or a - u >= rf) and (v == L or v - b >= rf)):
        raise AssertionError(f"patch geometry: splice [{a},{b}) not RF inside encode [{u},{v})")
    return (u, v), (a, b)


#: rough transient GPU memory per batched variant, in GiB (attention logits dominate; Cerberus: its Hydra blocks): sets
#: the first batch size tried.
PER_VARIANT_GB = {"enformer": 0.5, "borzoi": 3.0, "alphagenome": 8.0, "cerberus": 3.5}


def batch_size(kind: str, device: str, P: int) -> int:
    """SCORE_EG_ISM_BATCH if set; else as many variants as the free GPU memory suggests (<= P); 1 on the CPU.
    The batch size changes only floating-point summation order, never which numbers are computed."""
    env = os.environ.get("SCORE_EG_ISM_BATCH")
    if env:
        return max(1, int(env))
    if not str(device).startswith("cuda"):
        return 1
    import torch
    free, _total = torch.cuda.mem_get_info(torch.device(device))
    return max(1, min(P, int((free / 2 ** 30 - 1.0) // PER_VARIANT_GB[kind])))


def _run_batched(fn, items: List[Any], size: int) -> List[Any]:
    """fn(list) -> list, over chunks of `size`, halving on CUDA OOM (results are batch-size independent
    up to floating-point summation order)."""
    import torch
    out, i = [], 0
    while i < len(items):
        j = min(len(items), i + size)
        try:
            out.extend(fn(items[i:j]))
            STATS["batches"] += 1
            i = j
        except torch.cuda.OutOfMemoryError:
            if size == 1:
                raise
            torch.cuda.empty_cache()
            size = max(1, size // 2)
            STATS["oom_halvings"] += 1
    return out


# ============================================================================== the loop (mirror)

def session_class(backend):
    """What caches this backend's ISM: its own session, or SplitSession where it defines encode and decode; None runs
    the full loop."""
    cls = SESSIONS.get(type(backend).__name__)
    if cls is None and not getattr(backend, "_full_loop_because", None) and \
            all(callable(getattr(backend, name, None)) for name in ("encode", "decode")):
        cls = SplitSession
    return cls


def _ism_map_in_frame_fast(gene, enhancers, w, r, a, theta, rho, backend):
    """`score_eg._ism_map_in_frame`, with the P forwards of each enhancer served by a session."""
    sess_cls = session_class(backend)
    if sess_cls is not None and theta["assay"] != "multi":
        check_sizes()
        try:
            return _cached(gene, enhancers, w, r, a, theta, rho, backend, sess_cls)
        except NotLocal as exc:                                       # only SplitSession raises it
            backend._full_loop_because = str(exc)
            print(f"note: ISM runs the whole model for every shuffle: {exc}", file=sys.stderr)
    STATS["fallback"] += 1
    return _ORIG(gene, enhancers, w, r, a, theta, rho, backend)


def _cached(gene, enhancers, w, r, a, theta, rho, backend, sess_cls):
    x = S.augment(S.one_hot(w, gene, backend), a)
    per_track = theta["track_abs_order"] == "before"                  # A.3 1b
    scalar = S.gene_scalar_fn(gene, w, theta, rho, per_track=per_track, aug=a)
    sess = sess_cls(backend, x, r, scalar)
    STATS["sessions"] += 1
    try:
        u_wt = scalar(sess.wt())                                      # A.3 2, computed ONCE
        D: Dict[str, np.ndarray] = {}
        P = theta["ism_shuffles"]
        half = theta["ism_window"] // 2
        mode = S.FROZEN_ISM_WINDOW_MODE
        for e in enhancers:                                           # A.3 4
            m0 = e.mid() - w.start
            if not (0 <= m0 < w.length):
                continue
            if mode == "center":
                m = S.augment_position(m0, a, w.length)               # A.3 5
                p, q = m - half, m - half + theta["ism_window"]       # A.3 6
            elif mode == "start":
                p, q = S.augment_interval(e.start - w.start,
                                          e.start - w.start + theta["ism_window"], a, w.length)
            elif mode == "element":
                p, q = S.augment_interval(e.start - w.start, e.end - w.start, a, w.length)
            else:
                raise S.ConfigError(f"unknown ism_window_mode {mode!r}")
            want = q - p
            p, q = max(0, p), min(w.length, q)                        # A.3 7
            if q - p < max(1, want // 2):
                continue
            rng = np.random.RandomState(
                S.stable_seed(theta["seed"], gene.gid, e.eid, r, a.shift, a.rc))
            xs = [S.perturb(x, p, q, theta["ism_mode"], rng) for _ in range(P)]   # A.3 8, same RNG order
            d = np.empty((P,) + np.shape(u_wt), dtype=np.float64)
            for j, y in enumerate(sess.variants(xs, p, q)):           # A.3 9-10
                d[j] = u_wt - scalar(y)
            STATS["variants"] += P
            D[e.eid] = d
        return D, u_wt                                                # A.3 11
    finally:
        sess.close()


def _record_path(b) -> None:
    """The backend's provenance (-> the manifest's `runtime.ism_fast`) names the cached path and its settings."""
    prov = getattr(b, "provenance", None)
    if callable(prov):
        def provenance(_prov=prov):
            d = dict(_prov())
            if not any(STATS.values()):                               # a run without ISM records nothing
                return d
            d["ism_fast"] = {"session": getattr(session_class(b), "__name__", None),
                             "halo_bp": HALO_BP, "rf_bp": RF_BP, "dec_halo_bp": DEC_HALO_BP,
                             "batch_env": os.environ.get("SCORE_EG_ISM_BATCH"),
                             "stats": dict(STATS)}
            if getattr(b, "_full_loop_because", None):
                d["ism_fast"]["full_loop_because"] = b._full_loop_because
            return d
        b.provenance = provenance


def install() -> None:
    """Route ISM through the cached path. Idempotent; `score_eg.ism_map` and the frame guard are untouched.
    Every backend made afterwards reports the path in its provenance (_record_path)."""
    global _ORIG
    if getattr(S._ism_map_in_frame, "_ism_fast", False):
        return
    _ORIG = R.wrap("_ism_map_in_frame", _ism_map_in_frame_fast)        # the fallback calls what it replaces
    R.on_backend(_record_path)


_ism_map_in_frame_fast._ism_fast = True


def _check_edit(x, xs, p, q) -> None:
    for xj in xs:
        if not (np.array_equal(xj[:p], x[:p]) and np.array_equal(xj[q:], x[q:])):
            raise AssertionError(f"a perturbed input differs outside its lesion [{p}, {q})")


class Readout:
    """One variant's prediction on the rows the gene scalar reads, a column per readout track (NaN off the readout bins).

    The scalar slices y[lo:hi, tracks] (score_eg.gene_scalar_fn), so only [lo, hi) is kept: a whole column of a 1 Mb,
    1 bp model would be 8 MiB per track and shuffle."""

    def __init__(self, bins: np.ndarray, n_bins: int, tracks) -> None:
        self.lo = max(0, min(int(bins[0]), n_bins - 2))               # gene_scalar_fn's own lo and hi
        self.hi = max(int(bins[-1]) + 1, self.lo + 2)
        self.cols = {int(t): np.full(self.hi - self.lo, np.nan) for t in tracks}

    def put(self, track: int, bins: np.ndarray, values: np.ndarray) -> None:
        self.cols[int(track)][np.asarray(bins) - self.lo] = values

    def __getitem__(self, key):
        rows, tracks = key
        if rows.start < self.lo or rows.stop > self.hi:
            raise IndexError(f"rows {rows.start}:{rows.stop} are outside the kept readout rows {self.lo}:{self.hi}")
        return np.stack([self.cols[int(t)][rows.start - self.lo:rows.stop - self.lo] for t in tracks], axis=1)


# ============================================================================== Enformer

class EnformerISMSession:
    """enformer-pytorch: stem + conv tower cached at the 128 bp token grid (1,536 tokens); the transformer,
    crop, final pointwise and human head run on the batch exactly as `Enformer._trunk` + heads do."""

    def __init__(self, backend, x, r, scalar):
        backend._check_replicate(r)
        self.b, self.m, self.torch = backend, backend.model, backend._torch
        self.L = int(x.shape[0])
        self.x = x
        with self.torch.no_grad():
            h = backend._tensor(x)[None].transpose(1, 2)              # 'b n d -> b d n'
            self.tok = self.m.conv_tower(self.m.stem(h))              # (1, C, L/128)

    def _down(self, tok):
        m = self.m
        y = m.transformer(tok.transpose(1, 2))                        # 'b d n -> b n d'
        y = m.final_pointwise(m.crop_final(y))
        return m._heads["human"](y)                                   # (B, 896, 5313)

    def wt(self):
        with self.torch.no_grad():
            return self._down(self.tok)[0].float().cpu().numpy()

    def variants(self, xs, p, q):
        _check_edit(self.x, xs, p, q)
        (u, v), (a, b) = patch_spans(p, q, self.L)
        torch = self.torch

        def run(chunk):
            with torch.no_grad():
                # backend_enformer._tensor's conversion (from_numpy(...).float()), on the patch only
                h = torch.stack([torch.from_numpy(np.ascontiguousarray(xj[u:v])).float()
                                 for xj in chunk]).to(self.b.device).transpose(1, 2)
                pt = self.m.conv_tower(self.m.stem(h))                # (B, C, (v-u)/128)
                tok = self.tok.expand(len(chunk), -1, -1).clone()
                tok[:, :, a // ALIGN:b // ALIGN] = pt[:, :, (a - u) // ALIGN:(b - u) // ALIGN]
                y = self._down(tok).float().cpu().numpy()
            return list(y)
        return _run_batched(run, list(xs), batch_size("enformer", self.b.device, len(xs)))

    def close(self):
        self.tok = None


# ============================================================================== Borzoi / Flashzoi

class BorzoiISMSession:
    """borzoi-pytorch (Borzoi and Flashzoi): `get_embs_after_crop` split at the transformer. The encoder
    side (conv tower to 128 bp tokens, plus the two horizontal U-Net skips at 64 bp and 32 bp) is cached;
    the transformer runs on the batch; the upsampling half, the crop, the joined convs and the head run
    only over the readout bins' span (+ DEC_HALO_BP) for the backend's narrow tracks."""

    def __init__(self, backend, x, r, scalar):
        backend._select(r)
        self.b, self.m, self.torch = backend, backend.model, backend._torch
        self.L, self.x = int(x.shape[0]), x
        meta = backend.meta
        self.bins = np.asarray(sorted(set(int(v) for v in scalar.bins)), dtype=np.int64)
        self.tracks = tuple(int(t) for t in scalar.tracks)
        if not set(self.tracks) <= set(backend._narrow):
            raise AssertionError("the readout reads tracks the backend was not built for")
        # pre-crop 32 bp grid: output bin i is pre-crop bin i + crop_bins; decode tokens [t0, t1)
        cb, bs = meta.crop_bins, meta.bin_size
        lo_bp = (int(self.bins.min()) + cb) * bs - DEC_HALO_BP
        hi_bp = (int(self.bins.max()) + 1 + cb) * bs + DEC_HALO_BP
        self.t0, self.t1 = max(0, lo_bp // ALIGN), min(self.L // ALIGN, -(-hi_bp // ALIGN))
        with self.torch.no_grad():
            self.enc = self._encode(backend._tensor(x))               # (tok, h1, h0)

    def _encode(self, t):
        m = self.m
        x = m.conv_dna(t)
        x_unet0 = m.res_tower(x)
        x_unet1 = m.unet1(x_unet0)
        tok = m._max_pool(x_unet1)
        return tok, m.horizontal_conv1(x_unet1), m.horizontal_conv0(x_unet0)

    def _decode(self, tok, h1, h0):
        """(B, C, 4096) tokens and the full skips -> {track: column over the readout bins}, per variant."""
        m, torch, b = self.m, self.torch, self.b
        y = m.transformer(tok.permute(0, 2, 1)).permute(0, 2, 1)
        t0, t1 = self.t0, self.t1
        z = m.upsampling_unet1(y[:, :, t0:t1])
        z = z + h1[:, :, 2 * t0:2 * t1]
        z = m.separable1(z)
        z = m.upsampling_unet0(z)
        z = z + h0[:, :, 4 * t0:4 * t1]
        z = m.separable0(z)                                           # pre-crop 32 bp bins [4 t0, 4 t1)
        idx = torch.as_tensor(self.bins + b.meta.crop_bins - 4 * t0, dtype=torch.long, device=b.device)
        z = z.index_select(2, idx)                                    # readout bins only (head is pointwise)
        tt = torch.as_tensor(self.tracks, dtype=torch.long, device=b.device)
        out = b._head(z, tt).float().cpu().numpy()                    # (B, |tracks|, |bins|)
        res = []
        for k in range(out.shape[0]):
            y = Readout(self.bins, b.meta.n_bins, self.tracks)
            for j, tr in enumerate(self.tracks):
                y.put(tr, self.bins, out[k, j])
            res.append(y)
        return res

    def wt(self):
        with self.torch.no_grad():
            return self._decode(*self.enc)[0]

    def variants(self, xs, p, q):
        _check_edit(self.x, xs, p, q)
        (u, v), (a, b) = patch_spans(p, q, self.L)
        torch, dev = self.torch, self.b.device
        tok0, h10, h00 = self.enc

        def run(chunk):
            with torch.no_grad():
                h = torch.stack([torch.from_numpy(np.ascontiguousarray(xj[u:v].T, dtype=np.float32))
                                 for xj in chunk]).to(dev)
                pt, p1, p0 = self._encode(h)
                n = len(chunk)
                tok, h1, h0 = (t.expand(n, -1, -1).clone() for t in (tok0, h10, h00))
                tok[:, :, a // 128:b // 128] = pt[:, :, (a - u) // 128:(b - u) // 128]
                h1[:, :, a // 64:b // 64] = p1[:, :, (a - u) // 64:(b - u) // 64]
                h0[:, :, a // 32:b // 32] = p0[:, :, (a - u) // 32:(b - u) // 32]
                return self._decode(tok, h1, h0)
        return _run_batched(run, list(xs), batch_size("borzoi", self.b.device, len(xs)))

    def close(self):
        self.enc = None


# ============================================================================== AlphaGenome

class AlphaGenomeISMSession:
    """alphagenome-pytorch: `SequenceEncoder` (DNA embedder + six down blocks) cached -- the 128 bp trunk
    over the whole window, and the seven U-Net skips over the decoder's span only; the tower and the
    128 bp embedder run on the batch; the decoder, the 1 bp embedder and the sliced head run over the
    readout span (+ the backend's crop halo), as `backend_alphagenome._gathered_readout` does for
    gradients, for the backend's head columns."""

    def __init__(self, backend, x, r, scalar):
        backend._check_replicate(r)
        self.b, self.m, self.torch = backend, backend.model, backend._torch
        self.L, self.x = int(x.shape[0]), x
        self.bins = np.asarray(sorted(set(int(v) for v in scalar.bins)), dtype=np.int64)
        self.tracks = tuple(int(t) for t in scalar.tracks)           # positional: column j of the head's output
        halo = backend.crop_halo_bp
        self.c0 = max(0, int(self.bins.min()) - halo) // 128 * 128
        self.c1 = min(self.L, -(-(int(self.bins.max()) + 1 + halo) // 128) * 128)
        with self.torch.no_grad(), backend._autocast():
            trunk, inter = self._encode(backend._put(x))
            self.trunk = trunk                                        # (1, C, L/128)
            self.inter = {k: v[:, :, self.c0 // int(k.rsplit('_', 1)[1]):self.c1 // int(k.rsplit('_', 1)[1])].clone()
                          for k, v in inter.items()}
            del inter

    def _encode(self, x_t):
        m = self.m
        return m.encoder(m.dtype_policy.cast_to_compute(x_t))

    def _decode(self, trunk, inter):
        torch, b, m = self.torch, self.b, self.m
        oi = b._org
        tr = trunk.transpose(1, 2) + m.organism_embed(oi).unsqueeze(1)
        tr, _pair = m.tower(tr, compute_dtype=m.dtype_policy.compute_dtype)
        tr = tr.transpose(1, 2)
        emb128 = m.embedder_128bp(tr, oi, channels_last=False)
        dec = m.decoder(tr[:, :, self.c0 // 128:self.c1 // 128].clone(), dict(inter))
        pos = torch.as_tensor(self.bins - self.c0, dtype=torch.long, device=b.device)
        z = dec.index_select(2, pos)
        s = emb128.index_select(2, torch.as_tensor(self.bins // 128, dtype=torch.long, device=b.device))
        e1 = m.embedder_1bp(z, oi, skip_x=s, channels_last=False)     # (B, 1536, n)
        y = self._head(e1)                                            # (B, n, T)
        res = []
        for k in range(y.shape[0]):
            out = Readout(self.bins, b.meta.n_bins, self.tracks)
            for j in self.tracks:
                out.put(j, self.bins, y[k, :, j])
            res.append(out)
        return res

    def _head(self, emb):
        """`backend_alphagenome._sliced_head`, batched (it returns batch element 0 only)."""
        torch, b = self.torch, self.b
        from alphagenome_pytorch.heads import predictions_scaling
        head = b.model.heads[b.head_name]
        conv = head.convs["1"]
        w = conv.weight[0].index_select(0, b._cols)
        bias = conv.bias[0].index_select(0, b._cols)
        pred = torch.einsum("bcs,oc->bos", emb.float(), w.float()) + bias.float().view(1, -1, 1)
        scale = head.residual_scales["1"][0].index_select(0, b._cols).float()
        pred = torch.nn.functional.softplus(pred) * torch.nn.functional.softplus(scale.view(1, -1, 1))
        tm = head.track_means[0].index_select(0, b._cols).float().view(1, -1)
        pred = predictions_scaling(pred, track_means=tm, resolution=1,
                                   apply_squashing=head.apply_squashing, channels_last=False)
        return pred.transpose(1, 2).float().cpu().numpy()             # (B, n, T)

    def wt(self):
        with self.torch.no_grad(), self.b._autocast():
            return self._decode(self.trunk, self.inter)[0]

    def variants(self, xs, p, q):
        _check_edit(self.x, xs, p, q)
        (u, v), (a, bb) = patch_spans(p, q, self.L)
        torch, b = self.torch, self.b

        def run(chunk):
            with torch.no_grad(), b._autocast():
                xt = torch.stack([torch.from_numpy(np.ascontiguousarray(xj[u:v], dtype=np.float32))
                                  for xj in chunk]).to(b.device)
                pt, pint = self._encode(xt)
                n = len(chunk)
                trunk = self.trunk.expand(n, -1, -1).clone()
                trunk[:, :, a // 128:bb // 128] = pt[:, :, (a - u) // 128:(bb - u) // 128]
                inter = {}
                lo, hi = max(a, self.c0), min(bb, self.c1)
                for k, cv in self.inter.items():
                    s = int(k.rsplit("_", 1)[1])
                    t = cv.expand(n, -1, -1).clone()
                    if lo < hi:
                        t[:, :, (lo - self.c0) // s:(hi - self.c0) // s] = pint[k][:, :, (lo - u) // s:(hi - u) // s]
                    inter[k] = t
                del pint
                return self._decode(trunk, inter)
        return _run_batched(run, list(xs), batch_size("alphagenome", self.b.device, len(xs)))

    def close(self):
        self.trunk, self.inter = None, None


# ============================================================================== any model of your own

class NotLocal(Exception):
    """This model's encode and decode cannot be cached; the message says why. Its ISM then runs the full loop."""


#: backend class -> how far a change reaches through its encode, in bp, as found so far (RF_BP unless it needed more)
REACH: Dict[type, int] = {}
#: the largest relative difference two computations of the same values may show: fp32 round-off is about 1e-6
AGREE = 1e-4


def _map(fn, *zs):
    """fn on each array of one or more equal structures: an array, or a list, tuple or dict of arrays."""
    z = zs[0]
    if isinstance(z, dict):
        return {k: _map(fn, *(t[k] for t in zs)) for k in z}
    if isinstance(z, (list, tuple)):
        return type(z)(_map(fn, *ts) for ts in zip(*zs))
    return fn(*zs)


def _leaves(z) -> List[Any]:
    if isinstance(z, dict):
        z = list(z.values())
    return [a for part in z for a in _leaves(part)] if isinstance(z, (list, tuple)) else [z]


def _spliced(base, patch, lo: int, hi: int, off: int):
    """A copy of `base` with its positions [lo, hi) taken from `patch`, whose first position is base's position `off`."""
    part = patch[..., lo - off:hi - off]
    if hasattr(base, "at"):                                           # JAX, whose arrays cannot be written to
        return base.at[..., lo:hi].set(part)
    out = base.clone() if hasattr(base, "clone") else np.array(base)  # PyTorch; NumPy
    out[..., lo:hi] = part
    return out


class SplitSession:
    """Cached ISM for a backend that defines encode and decode (docs/extending.md): `decode(encode(x, replicate),
    replicate)` is `forward(x, replicate)`, and encode is the part that only reads nearby DNA.

    encode's output is cached for the wild type, and each shuffle re-encodes only the stretch it changes, with a margin.
    Nothing is declared about the model; what it returns is checked instead, and a model that fails runs the full loop:
      * the re-encoded stretch is longer than the part that is used, and in what is left over it must equal the wild
        type's encoding (to AGREE): otherwise a change reaches further than the margin allows for, which then doubles,
        or encode depends on the whole sequence, or on where in it a stretch lies;
      * the readout of one shuffle is compared with that of forward itself, for each replicate."""

    def __init__(self, backend, x, r, scalar):
        self.b, self.r, self.x, self.L, self.scalar = backend, r, x, int(x.shape[0]), scalar
        self.z = self._call(backend.encode, x)
        self.bp = _map(self._bp_per_position, self.z)
        self.scale = _map(lambda a: float(abs(a).max()) or 1.0, self.z)
        self.step = min(self.L & -self.L, 2048)                       # the grid patches start on: a model's own pooling
        for bp in _leaves(self.bp):                                   # stays aligned to it
            self.step = self.step * bp // math.gcd(self.step, bp)
        if self.L % self.step:
            raise NotLocal(f"a {self.L} bp input has no grid that fits encode's positions ({_leaves(self.bp)} bp each)")
        self.rf = REACH.get(type(backend), RF_BP)

    def _call(self, fn, *args):
        """encode, decode or forward. An error is the model's own; it sends its ISM to the full loop, which may show it."""
        try:
            return fn(*args, self.r)
        except Exception as exc:                                      # noqa: BLE001
            if type(exc).__name__ == "OutOfMemoryError":
                raise
            raise NotLocal(f"{fn.__name__} failed: {type(exc).__name__}: {exc}") from exc

    def _bp_per_position(self, a) -> int:
        n = int(a.shape[-1])
        if n == 0 or self.L % n:
            raise NotLocal(f"encode returns {n} positions for {self.L} bp: positions must be the last axis and each "
                           "must cover the same number of bases")
        return self.L // n

    def _agrees(self, patch, u: int, bands) -> bool:
        """Whether the stretches `bands` of the window could be compared, and equal the wild type's encoding."""
        seen, same = False, True
        for z, pt, bp, scale in zip(*(map(_leaves, (self.z, patch, self.bp, self.scale)))):
            for lo, hi in bands:
                i, j = -(-lo // bp), hi // bp
                if j > i:
                    seen = True
                    same &= float(abs(z[..., i:j] - pt[..., i - u // bp:j - u // bp]).max()) <= AGREE * scale
        return seen and same

    def _encoding(self, xj, p: int, q: int):
        """The shuffled window's encoding."""
        while True:
            rf = self.rf
            (u, v), (a, b) = patch_spans(p, q, self.L, 4 * max(rf, self.step), rf, self.step)
            patch = self._call(self.b.encode, xj[u:v])
            if (u, v) == (0, self.L):                                 # a short window: nothing to splice
                return patch
            for pt, bp in zip(_leaves(patch), _leaves(self.bp)):
                if int(pt.shape[-1]) * bp != v - u:
                    raise NotLocal(f"encode returns {int(pt.shape[-1])} positions for {v - u} bp, and {self.L // bp} for "
                                   f"{self.L} bp")
            # the two stretches outside the spliced part, away from the patch's own edges (which are not the window's)
            if self._agrees(patch, u, ((u + (rf if u else 0), a), (b, v - (rf if v < self.L else 0)))):
                return _map(lambda z, pt, bp: _spliced(z, pt, a // bp, b // bp, u // bp), self.z, patch, self.bp)
            if rf * 2 > self.L // 16:
                raise NotLocal(f"encode's output changes more than {rf} bp from a changed base, or depends on the whole "
                               "sequence")
            self.rf = REACH[type(self.b)] = rf * 2

    def wt(self):
        return self._call(self.b.decode, self.z)

    def variants(self, xs, p, q):
        _check_edit(self.x, xs, p, q)
        for xj in xs:
            y = self._call(self.b.decode, self._encoding(xj, p, q))
            checked = getattr(self.b, "_split_checked", frozenset())
            if self.r not in checked:                                  # a replicate's weights are its own
                y = np.array(y)                                       # forward may reuse the buffer decode returned
                got, want = self.scalar(y), self.scalar(self._call(self.b.forward, xj))
                if np.max(np.abs(np.subtract(got, want))) > AGREE * max(0.1, float(np.max(np.abs(want)))):
                    raise NotLocal(f"decode(encode(x)) does not give the prediction that forward gives (replicate {self.r})")
                self.b._split_checked = checked | {self.r}
            yield y

    def close(self):
        self.z = None


SESSIONS = {"EnformerBackend": EnformerISMSession,
            "BorzoiBackend": BorzoiISMSession,
            "FlashzoiBackend": BorzoiISMSession,
            "AlphaGenomeBackend": AlphaGenomeISMSession,
            # score.py --lean-alphagenome builds this subclass; it changes only the gradient path, so ISM keeps
            # AlphaGenome's session
            "LeanAlphaGenomeBackend": AlphaGenomeISMSession}
