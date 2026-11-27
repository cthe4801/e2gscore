"""
backend_alphagenome.py -- AlphaGenome for `score_eg.py`, through the `alphagenome_pytorch` port (pinned in
requirements-alphagenome.txt, which also says how to convert the weights).

    forward(x, replicate)              (1,048,576, 4) one-hot -> (1,048,576, n) predictions, float32
    scalar_gradient(x, replicate, fn)  -> (1,048,576, 4) d fn(forward(x)) / dx, raw (not gradient x input)
    provenance()                       -> what ran, for the run manifest

Frames: 1 bp outputs, no crop.
The n columns are the readout's tracks only: `ALPHAGENOME_META.tracks` numbers them 0..n-1 and `ABSOLUTE_TRACKS`
holds their indices in the head. `replicate` is 1 (or the engine's ENSEMBLE, the same thing): there is one
checkpoint. Precision: fp32, or bf16 under SCORE_EG_AG_PRECISION, with TF32 off (`backends_shared.pin_fp32`); the
readout and its torch mirror in fp32.

Easy to get silently wrong, so each is asserted or derived:

1. Positional against absolute track indices: `_check_track_contract` asserts that the metadata numbers the columns
   `forward` returns. A mismatch would read the wrong track and raise nothing.
2. `scalar_gradient` returns the raw 4-channel gradient: the engine mean-subtracts across the four channels before
   it takes the reference base, and `grad * input` would already have zeroed three of them.
3. The gradient never builds the 1 bp head over 1 Mb, which does not fit: the head acts on each position and each
   track alone, so restricting it to the readout's positions and tracks is exact (`_gathered_readout`,
   `_sliced_head`).
4. The gene scalar is mirrored in torch for autograd and compared with `fn` on every call, to `SCALAR_GATE_RTOL`.
5. The readout is upcast to fp32 before any reduction, whatever the trunk computed in, as the port's `predict()`
   does: a sum of ~12,000 bf16 values would lose more than the model's own numerics.
"""

from __future__ import annotations

import os

# Read once, when CUDA's caching allocator starts. The 1 Mb activations are large and short-lived; expandable segments
# let the allocator grow one region instead of failing on fragmentation.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from typing import Any, Callable, Dict, FrozenSet, Optional, Tuple

import numpy as np

import score_eg as S
from backends_shared import file_sha256, pin_fp32

#: Head (absolute) track indices per (assay, cell_type); the positional blocks, their strands and the provenance of
#: each index are in `score_eg.ALPHAGENOME_META`. Strands match these entries by position, so the order here and the
#: strand map there move together, or a '-' gene reads the sense track and nothing raises.
ABSOLUTE_TRACKS: Dict[Tuple[str, str], Tuple[int, ...]] = {
    # 119 polyA+ (+)  120 total (+)  390 polyA+ (-)  391 total (-)
    # 571 polyA+ (.)
    ("rnaseq", "k562"): (119, 120, 390, 391, 571),
    ("cage", "k562"): (150, 423),      # the only two K562 rows of 640
    ("procap", "k562"): (2, 8),        # the only two K562 rows of 128
    # The CAGE cell-type sets: `_alphagenome_cage_tracks` fixes both the pairing (sample k is (k, k + 273)) and the
    # order the strand map is built against.
    ("cage", "all"): S._alphagenome_cage_tracks(
        range(S.ALPHAGENOME_CAGE_N_SAMPLES)),
    ("cage", "not-k562"): S._alphagenome_cage_tracks(
        S.ALPHAGENOME_CAGE_NOT_K562_ORDINALS),
    **{("cage", name): S._alphagenome_cage_tracks([k])
       for name, k in S.ALPHAGENOME_CAGE_RAND1_ORDINALS.items()},
}

ASSAY_HEAD = {"rnaseq": "rna_seq", "cage": "cage", "procap": "procap"}


#: Path to the converted AlphaGenome PyTorch checkpoint. There is no
#: default: set ALPHAGENOME_PT_WEIGHTS, or pass weights= explicitly. See
#: requirements-alphagenome.txt for how to produce the file.
DEFAULT_WEIGHTS = os.environ.get("ALPHAGENOME_PT_WEIGHTS")

#: Relative tolerance of the torch-against-numpy gene-scalar check. The two sides reduce ~12,000 fp32 predictions in
#: different orders (round-off ~1e-7); a wrong track set, a dropped log, a mean for a sum or a missing strand mask
#: each move the scalar by more than 1%.
SCALAR_GATE_RTOL = 1e-5


class _SkipsOnHost(dict):
    """The encoder's U-Net skips, held in host RAM until popped.

    The decoder pops each skip just before its up-block uses it, so moving it back to the device in `pop` transfers
    it exactly when needed; `.to(device)` is differentiable, so the gradient still reaches the encoder.
    """

    def __init__(self, mapping, device):
        super().__init__(mapping)
        self._device = device

    def pop(self, key, *default):
        v = super().pop(key, *default)
        if hasattr(v, "to"):
            return v.to(self._device, non_blocking=True)
        return v


class AlphaGenomeBackend(S.Backend):
    """AlphaGenome through the `alphagenome_pytorch` port."""

    # No attention(): the tower attends on 128 bp tokens over 1 bp outputs, where validate refuses method=attention.
    IMPLEMENTS: FrozenSet[str] = frozenset({"forward", "scalar_gradient"})

    def __init__(self, meta, theta: Dict[str, Any], *,
                 weights: str = DEFAULT_WEIGHTS,
                 fasta: Optional[str] = None,
                 device: str = "cuda",
                 precision: Optional[str] = None):
        # torch is imported here so that the module imports, and the self-test runs, without it.
        import torch
        from alphagenome_pytorch import AlphaGenome
        from alphagenome_pytorch.config import DtypePolicy

        self.meta = meta
        self._torch = torch

        self.key = (theta["assay"], theta["cell_type"])
        if self.key not in ABSOLUTE_TRACKS:
            raise S.ConfigError(
                "backend_alphagenome has no head-space indices for "
                f"{self.key}. Known: {sorted(ABSOLUTE_TRACKS)}.")
        self.head_name = ASSAY_HEAD[theta["assay"]]
        self.absolute_tracks = ABSOLUTE_TRACKS[self.key]
        self._check_track_contract()

        self.precision = (precision or os.environ.get("SCORE_EG_AG_PRECISION")
                          or "fp32")
        if self.precision not in ("bf16", "fp32"):
            raise S.ConfigError(
                f"precision must be bf16 or fp32, got {self.precision!r}")
        self._theta_scalar = self._freeze_scalar_theta(theta)

        self.weights = weights
        self.fasta = fasta
        self.device = device
        if not weights or not os.path.exists(weights):
            where = weights if weights else (
                "<unset>; set ALPHAGENOME_PT_WEIGHTS or pass weights=")
            raise S.ConfigError(
                f"no AlphaGenome PyTorch weights at {where}. Convert the "
                "JAX/Orbax checkpoint:\n"
                "  agt convert --input <alphagenome-all-folds> "
                "--output alphagenome.pth\n"
                "then set ALPHAGENOME_PT_WEIGHTS. Do NOT substitute a "
                "third-party mirror of the weights: the numerical "
                "agreement reported for this backend was established "
                "only against that conversion.")
        self.weights_sha256 = file_sha256(weights)

        policy = (DtypePolicy.mixed_precision() if self.precision == "bf16"
                  else DtypePolicy.full_float32())
        # TF32 is a separate axis from the dtype policy `self.precision`; the manifest keeps them apart
        # (`precision_flags` against `precision`).
        self._precision = pin_fp32(self._torch, device)
        # What the dtype policy resolved to, spelled out for the manifest.
        self._dtype_policy = {
            "dtype_policy_name": type(policy).__name__,
            "dtype_policy_compute": str(getattr(policy, "compute_dtype", None)),
            "dtype_policy_autocast_enabled":
                str(getattr(policy, "compute_dtype", None)) != "torch.float32"}
        # How the 1 Mb backward fits in memory (SCORE_EG_AG_OFFLOAD):
        #   skips  (default) gradient checkpointing, and the seven U-Net skips (~7.4 GB) parked in host RAM
        #   both   the same plus save_on_cpu, which stages only the checkpoint boundaries (needs the relaxation below)
        #   all    no checkpointing; save_on_cpu stages every saved tensor (~248 GB of host RAM, slow)
        #   none   no offload: fits only with the decoder crop below
        #   auto   per gene: `both` when the decoder crop is longer than SCORE_EG_AG_AUTO_MAX_CROP_BP, else none, since
        #          a cropped decoder usually fits a 48 GB card and offload costs time
        mode = os.environ.get("SCORE_EG_AG_OFFLOAD", "skips").lower()
        if mode not in ("skips", "both", "all", "1", "none", "0", "auto"):
            raise S.ConfigError(f"SCORE_EG_AG_OFFLOAD={mode!r}: use skips, both, all, none or auto")
        self.offload_auto = False
        if mode in ("1", "all"):
            self.offload, self.offload_skips = True, False
        elif mode in ("0", "none"):
            self.offload, self.offload_skips = False, False
        elif mode == "both":
            self.offload, self.offload_skips = True, True
        elif mode == "auto":
            self.offload, self.offload_skips = False, False
            self.offload_auto = True
        else:
            self.offload, self.offload_skips = False, True
        self.offload_mode = mode
        self.auto_max_crop_bp = int(
            os.environ.get("SCORE_EG_AG_AUTO_MAX_CROP_BP", "393216"))
        # Decoder crop: `_gathered_readout` runs the 1 bp decoder only over the readout span plus a halo, 128 bp
        # aligned, not over 1 Mb. The decoder's receptive field is 762 bp per side (k=5 'same' convolutions,
        # per-channel norms, pointwise skips), so a 2,048 bp halo changes a readout position only by the round-off
        # that kernel choice already brings between sequence lengths (about 4e-7). The encoder and the tower still
        # see the whole window. SCORE_EG_AG_DECODER_CROP=0 runs the full decoder.
        self.decoder_crop = os.environ.get("SCORE_EG_AG_DECODER_CROP",
                                           "1") != "0"
        self.crop_halo_bp = int(os.environ.get("SCORE_EG_AG_CROP_HALO_BP",
                                               "2048"))
        if self.crop_halo_bp < 762:
            raise S.ConfigError(f"SCORE_EG_AG_CROP_HALO_BP={self.crop_halo_bp}: below the decoder's 762 bp field "
                                "the cropped readout is not the full decoder's")
        self._crop_stats = {"n": 0, "n_cropped": 0, "n_offloaded": 0,
                            "crop_bp_sum": 0}
        self._last_crop = None
        self.reclaim_before_backward = (
            os.environ.get("SCORE_EG_AG_RECLAIM", "1") == "1")
        # save_on_cpu and the port's non-reentrant checkpointing trip torch's recompute check, which compares saved
        # tensors by position: save_on_cpu reorders two parameter tensors, not their values. Relaxing that one check
        # lets the two compose. It is a safety check switched off, so `provenance()` reports it, and `both` belongs
        # only on a build whose gradients were checked against `all`.
        self.grad_checkpointing = (not self.offload) or self.offload_skips
        if (self.offload or self.offload_auto) and self.grad_checkpointing:
            import functools
            from torch.utils import checkpoint as ckpt
            import alphagenome_pytorch.model as agm
            if not getattr(agm, "_score_eg_ckpt_relaxed", False):
                agm.checkpoint = functools.partial(
                    ckpt.checkpoint, determinism_check="none")
                agm._score_eg_ckpt_relaxed = True
        self.model = AlphaGenome.from_pretrained(
            weights, dtype_policy=policy, device=device,
            gradient_checkpointing=self.grad_checkpointing)
        self.model.eval()
        # Gradients with respect to the input only: `.eval()` leaves requires_grad on, and every backward would also
        # fill 1.8 GB of parameter gradients nobody reads.
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._compute_dtype = self.model.dtype_policy.compute_dtype
        self._org = torch.zeros(1, dtype=torch.long, device=device)
        self._cols = torch.as_tensor(self.absolute_tracks,
                                     dtype=torch.long, device=device)

        self.gate_worst = 0.0
        self.n_forward = 0
        self.n_gradient = 0

    # -------------------------------------------------------------- setup
    def _check_track_contract(self) -> None:
        positional = self.meta.tracks[self.key]
        if tuple(positional) != tuple(range(len(self.absolute_tracks))):
            raise S.ConfigError(
                f"ALPHAGENOME_META.tracks[{self.key}] = {positional}, but "
                f"this backend returns {len(self.absolute_tracks)} columns "
                "positionally, so the metadata must be "
                f"{tuple(range(len(self.absolute_tracks)))}. Those indices "
                "are positions in the array `forward` returns, NOT "
                f"absolute head indices ({self.absolute_tracks}).")

    def _freeze_scalar_theta(self, theta: Dict[str, Any]) -> Dict[str, Any]:
        if theta["inverse_transform"]:
            raise S.ConfigError(
                "inverse_transform=true is not implementable on "
                "AlphaGenome: the head already returns experimental-data "
                "scale (predictions_scaling), which is why "
                "ALPHAGENOME_META.scalar_is_squashed is False.")
        for name, op in (("track_agg", theta["track_agg"]),):
            if op not in ("sum", "mean"):
                raise S.ConfigError(
                    f"{name}={op!r} is not expressible in this backend's "
                    "torch mirror. `sum` and `mean` are linear so they "
                    "become a weight vector; `max` would need its own "
                    "handling and no AlphaGenome arm uses it.")
        return {"track_agg": theta["track_agg"], "bin_agg": S.FROZEN_BIN_AGG,
                "log_scalar": bool(theta["log_scalar"]),
                "pseudocount": float(S.FROZEN_PSEUDOCOUNT),
                "log_base": self.meta.log_base}

    def _offload(self, force: Optional[bool] = None):
        """save_on_cpu for saved tensors, or a no-op when off; `force` overrides the setting for one call (`auto`)."""
        import contextlib
        import torch
        if not (self.offload if force is None else force):
            return contextlib.nullcontext()
        # Not pinned: `all` stages ~248 GB in host RAM, and page-locking that much would starve the host.
        return torch.autograd.graph.save_on_cpu(pin_memory=False)

    def _autocast(self):
        return self._torch.autocast(
            "cuda" if self.device.startswith("cuda") else "cpu",
            dtype=self._compute_dtype,
            enabled=self._compute_dtype != self._torch.float32)

    def _put(self, x: np.ndarray):
        """(L, 4) float64 from `one_hot` -> (1, L, 4) float32 on device."""
        t = self._torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        return t.unsqueeze(0).to(self.device)

    # ------------------------------------------------------------ forward
    def forward(self, x: np.ndarray, replicate: Any) -> np.ndarray:
        """x: (1_048_576, 4) one-hot -> (1_048_576, n_tracks)."""
        self._check_replicate(replicate)
        torch = self._torch
        with torch.no_grad():
            out = self.model.predict(self._put(x), organism_index=0,
                                     heads=[self.head_name], resolutions=[1])
            y = (out[self.head_name][1][0]
                 .index_select(1, self._cols).float().cpu().numpy())
        del out
        self.n_forward += 1
        n_tracks = len(self.meta.tracks[self.key])
        assert y.shape == (self.meta.n_bins, n_tracks), \
            (f"forward must return ({self.meta.n_bins}, {n_tracks}) -- the "
             f"columns ALPHAGENOME_META names, positionally -- got {y.shape}")
        return y

    # -------------------------------------------------------- sliced head
    def _gathered_readout(self, x_t, bins, offload_skips: Optional[bool] = None):
        """The forward pass, gathered to the readout positions `bins` before the 1 bp embedder.

        The port's `_compute_embeddings_ncl` up to the decoder (cropped, see `__init__`), then the gather. That is what
        makes the 1 Mb backward fit: the 1 bp embeddings and their cotangent would take 12.9 GB. The gather is exact:
        the output embedder acts on each position alone (its norm is an inference-mode BatchNorm, a per-channel
        constant), and its only mixing, the skip's repeat_interleave, maps position p to 128 bp bin p // 128. So the
        skip is gathered at `bins // 128`, and the port's module runs unmodified with nothing left to upsample; a wrong
        index map would shift the skip by up to 127 bp and raise nothing. `offload_skips` overrides the setting for
        one call (`auto`).
        """
        torch = self._torch
        m = self.model
        oi = self._org
        if offload_skips is None:
            offload_skips = self.offload_skips
        dna = m.dtype_policy.cast_to_compute(x_t)
        trunk, intermediates = m.encoder(dna)
        L = x_t.shape[1]
        crop = None
        if self.decoder_crop and bins is not None and bins.numel() > 0:
            b_lo, b_hi = int(bins.min()), int(bins.max()) + 1
            lo_bp = max(0, b_lo - self.crop_halo_bp) // 128 * 128
            hi_bp = min(L, -(-(b_hi + self.crop_halo_bp) // 128) * 128)
            if hi_bp - lo_bp < L:
                crop = (lo_bp, hi_bp)
        if crop is not None:
            # 128 bp-aligned bounds cut every skip's resolution on a bin boundary; `.clone()` keeps the inputs small and
            # contiguous.
            lo_bp, hi_bp = crop
            sliced = {}
            for k, v in intermediates.items():
                b = int(k.rsplit("_", 1)[1])
                sliced[k] = v[:, :, lo_bp // b: hi_bp // b].clone()
            intermediates = sliced
            del sliced
        if offload_skips:
            # The seven skips (~7.4 GB) stay live from the encoder to the decoder: park them in host RAM until their
            # up-block asks. Plain, differentiable transfers, so unlike save_on_cpu this composes with checkpointing.
            intermediates = _SkipsOnHost(
                {k: v.to("cpu", non_blocking=True)
                 for k, v in intermediates.items()},
                self.device)
        trunk = trunk.transpose(1, 2)
        trunk = trunk + m.organism_embed(oi).unsqueeze(1)
        trunk, _pair = m.tower(trunk,
                               compute_dtype=m.dtype_policy.compute_dtype)
        trunk_ncl = trunk.transpose(1, 2)
        emb128 = m.embedder_128bp(trunk_ncl, oi, channels_last=False)
        if crop is not None:
            decoded = m.decoder(
                trunk_ncl[:, :, lo_bp // 128: hi_bp // 128].clone(),
                intermediates)
            z = decoded.index_select(2, bins - lo_bp)   # (B, 768, n)
        else:
            decoded = m.decoder(trunk_ncl, intermediates)   # (B, 768, S)
            z = decoded.index_select(2, bins)               # (B, 768, n)
        del decoded
        self._last_crop = crop
        s = emb128.index_select(
            2, torch.div(bins, 128, rounding_mode="floor"))
        emb1 = m.embedder_1bp(z, oi, skip_x=s,
                              channels_last=False)     # (B, 1536, n)
        return self._sliced_head(emb1, None)            # (n, kept)

    def _sliced_head(self, emb_ncl, bins):
        """The 1 bp head at the positions `bins` (None: `emb_ncl` is already gathered) and the kept tracks only.

        Exact: the head (1x1 conv, softplus times softplus(residual scale), `predictions_scaling`) acts on each
        position and each output track alone. emb_ncl is (1, C, S); returns (n, kept) fp32 on the experimental scale,
        what `forward` returns at `bins`.
        """
        torch = self._torch
        from alphagenome_pytorch.heads import predictions_scaling
        head = self.model.heads[self.head_name]
        conv = head.convs["1"]
        o = 0                                           # human
        z = emb_ncl if bins is None else emb_ncl.index_select(2, bins)
        w = conv.weight[o].index_select(0, self._cols)  # (n_kept, C)
        b = conv.bias[o].index_select(0, self._cols)    # (n_kept,)
        pred = (torch.einsum("bcs,oc->bos", z.float(), w.float())
                + b.float().view(1, -1, 1))
        scale = head.residual_scales["1"][o].index_select(
            0, self._cols).float()
        pred = (torch.nn.functional.softplus(pred)
                * torch.nn.functional.softplus(scale.view(1, -1, 1)))
        tm = (head.track_means[o].index_select(0, self._cols)
              .float().view(1, -1))
        pred = predictions_scaling(pred, track_means=tm, resolution=1,
                                   apply_squashing=head.apply_squashing,
                                   channels_last=False)
        return pred[0].transpose(0, 1)                  # (n, kept)

    # ----------------------------------------------------------- gradient
    def scalar_gradient(
            self, x: np.ndarray, replicate: Any,
            scalar_fn: Callable[[np.ndarray], float]) -> np.ndarray:
        """d scalar_fn(forward(x)) / dx as (L, 4), raw (not grad * input): a torch mirror of the scalar, one
        backward pass, then the mirror checked against `scalar_fn`."""
        self._check_replicate(replicate)
        torch = self._torch
        bins = list(getattr(scalar_fn, "bins", ()))
        kept = list(getattr(scalar_fn, "tracks", ()))
        if not bins:
            raise S.ConfigError("gene_scalar_fn advertised no readout bins")
        if not kept:
            raise S.ConfigError("the strand mask removed every track")
        tt = self._theta_scalar
        n_tracks = len(self.meta.tracks[self.key])

        bt = torch.as_tensor(np.asarray(bins, dtype=np.int64),
                             device=self.device)
        # The span the decoder will run over, which also decides the offload under `auto`.
        crop_bp = self.meta.seq_len
        if self.decoder_crop:
            b_lo, b_hi = int(min(bins)), int(max(bins)) + 1
            crop_bp = (min(self.meta.seq_len,
                           -(-(b_hi + self.crop_halo_bp) // 128) * 128)
                       - max(0, b_lo - self.crop_halo_bp) // 128 * 128)
        if self.offload_auto:
            heavy = crop_bp > self.auto_max_crop_bp
            use_offload, use_skips = heavy, heavy
        else:
            use_offload, use_skips = self.offload, self.offload_skips
        self._crop_stats["n"] += 1
        self._crop_stats["crop_bp_sum"] += int(crop_bp)
        self._crop_stats["n_cropped"] += int(
            self.decoder_crop and crop_bp < self.meta.seq_len)
        self._crop_stats["n_offloaded"] += int(use_offload)
        # The strand mask and track_agg as one weight vector (`sum` and `mean` are linear).
        wv = np.zeros(n_tracks, dtype=np.float32)
        wv[kept] = (1.0 / len(kept)) if tt["track_agg"] == "mean" else 1.0
        wt = torch.as_tensor(wv, device=self.device)

        xg = self._put(x).requires_grad_(True)
        with self._offload(force=use_offload), self._autocast():
            y = self._gathered_readout(xg, bt, offload_skips=use_skips)
        per_bin = (y * wt.unsqueeze(0)).sum(dim=1)      # A.2 8
        total = (per_bin.sum() if tt["bin_agg"] == "sum"
                 else per_bin.mean())                   # A.2 12
        if tt["log_scalar"]:                            # A.2 14-15
            arg = total + tt["pseudocount"] + S.LOG_EPS
            u = torch.log2(arg) if tt["log_base"] == "2" else torch.log(arg)
        else:
            u = total
        if self.reclaim_before_backward:
            # The backward starts with a 3 GiB allocation (the decoder output's gradient); returning the forward's
            # cached blocks first is what lets it fit, for one sync per gene.
            torch.cuda.empty_cache()
        u.backward()

        g = xg.grad.detach()[0].float().cpu().numpy()
        y_np = y.detach().float().cpu().numpy()
        u_t = float(u.detach())
        del y, per_bin, total, u, xg

        if not np.isfinite(g).all():
            raise RuntimeError(
                f"non-finite gradient: {(~np.isfinite(g)).sum():,} of "
                f"{g.size:,} entries (precision={self.precision}).")

        # The check of the mirror, on every call: `scalar_fn` takes the full-length array; the zeros outside `bins`
        # reduce only into bins it does not read.
        y_probe = np.zeros((self.meta.n_bins, n_tracks), dtype=np.float64)
        y_probe[np.asarray(bins, dtype=np.int64)] = y_np
        u_np = float(scalar_fn(y_probe))
        # The readout as differentiated (u) and un-logged (T); the frame agreement gate reads T.
        self._last_u = u_np
        lin = getattr(scalar_fn, "linear", None)
        self._last_T = float(lin(y_probe)) if lin is not None else float("nan")
        rel = abs(u_t - u_np) / max(1.0, abs(u_np))
        self.gate_worst = max(self.gate_worst, rel)
        if not (rel <= SCALAR_GATE_RTOL):
            raise RuntimeError(
                "the torch gene scalar and GENE-SCALAR disagree: "
                f"torch={u_t!r} numpy={u_np!r} rel={rel:.3e} > "
                f"{SCALAR_GATE_RTOL:.0e}, on {len(bins):,} bins x "
                f"{len(kept)} tracks. A difference this large is a wiring "
                "error (track set, log, reduction order), not round-off.")
        if not np.isfinite(u_np):
            raise ValueError(
                "the gene scalar is not finite on the reference sequence")

        self.n_gradient += 1
        assert g.shape == (self.meta.seq_len, 4), \
            f"gradient must be ({self.meta.seq_len}, 4), got {g.shape}"
        return g

    # --------------------------------------------------------------- misc
    @staticmethod
    def _check_replicate(replicate: Any) -> None:
        if replicate not in (1, "1", "ENSEMBLE"):
            raise ValueError(
                "one AlphaGenome checkpoint is loaded; "
                f"replicate={replicate!r}. The all_folds checkpoint holds "
                "one parameter tree, so replicates > 1 would re-score "
                "identical weights and misreport it as an ensemble.")

    def provenance(self) -> dict:
        """What actually ran, for the run manifest."""
        import torch
        return {"backend": "alphagenome-pytorch", "weights": str(self.weights),
                "weights_sha256": self.weights_sha256,
                "precision": self.precision, "device": self.device,
                "precision_flags": self._precision, **self._dtype_policy,
                "torch": torch.__version__,
                "absolute_tracks": list(self.absolute_tracks),
                "positional_tracks": list(self.meta.tracks[self.key]),
                "head": self.head_name,
                # the memory strategy as resolved, not as requested
                "offload_mode": self.offload_mode,
                "offload_save_on_cpu": self.offload,
                "offload_skips_to_host": self.offload_skips,
                "gradient_checkpointing": self.grad_checkpointing,
                "reclaim_cache_before_backward": self.reclaim_before_backward,
                # a safety check switched off (see __init__)
                "checkpoint_determinism_check_relaxed": bool(
                    (self.offload or self.offload_auto)
                    and self.grad_checkpointing),
                # the decoder crop and the per-gene offload decisions
                "decoder_crop": self.decoder_crop,
                "crop_halo_bp": self.crop_halo_bp,
                "offload_auto": self.offload_auto,
                "auto_max_crop_bp": self.auto_max_crop_bp,
                "crop_stats": dict(
                    self._crop_stats,
                    crop_bp_mean=(self._crop_stats["crop_bp_sum"]
                                  / max(1, self._crop_stats["n"]))),
                "model_params_frozen": True,
                "sliced_head": True,
                "gather_before_embedder_1bp": True,
                "scalar_gate_rtol": SCALAR_GATE_RTOL,
                "scalar_gate_worst_rel": self.gate_worst,
                "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                "n_forward": self.n_forward, "n_gradient": self.n_gradient,
                "fasta": self.fasta}
