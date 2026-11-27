"""
backend_ntv3.py -- NTv3 (InstaDeepAI/NTv3_tracks_1mb) for `score_eg.py`: forward and input gradients, fp32.

WHAT IS RUN. The authors' own PyTorch modules (`modeling_ntv3.py`, `configuration_ntv3.py` of
InstaDeepAI/NTv3_pretrained at CODE_REVISION) and weights (`model.safetensors` of NTv3_tracks_1mb at REVISION), both
pinned and checked by sha256. The files are imported by path: `trust_remote_code` is never used, so nothing is fetched
or executed from the Hub at run time. This backend calls those modules; it reimplements only the attention call, in
query chunks (see NTv3Engine._mha), and a gate compares that with the authors' module.

MODEL FACTS (each read from the pinned config, track_metadata.json or the modelling code):
  input 1,048,576 bp, 16 tokens (A T C G N, a t c g n: lowercase = RepeatMasker soft mask, 6 more special tokens)
  stem 1 bp -> max-pool -> 6 encoder blocks (1,024 -> 2,048 channels) -> 128 bp, 14 transformer layers (8 query heads
  sharing 2 key/value heads, genomic rotary positions, 8,192 tokens), 7 decoder blocks back to 1 bp, 1,024 channels
  head: central 37.5 % only = 393,216 bp, offset 327,680 (`crop_sequence_center`); 7,362 human tracks, softplus,
  species-conditioned; the trunk is NOT species-conditioned in this checkpoint (conditions_dims = [])
  711,256,680 parameters, float32, one checkpoint (no replicates)

FOUR THINGS THAT WOULD BE SILENTLY WRONG:

1. SOFT MASK. The model was trained on soft-masked sequence and lowercase bases have their own tokens, but score_eg
   reads its FASTA with `sequence_always_upper=True` and hands backends a case-less (L, 4) one-hot. So `note_window`
   (called by the `one_hot` wrapper in ntv3_register) reads the same window with case kept, requires its upper-cased
   form to equal the sequence score_eg used, and refuses a FASTA with no lowercase (an upper-case genome would run and
   give plausible numbers).

2. WHAT THE GRADIENT IS. The model takes tokens. `x` (L, 4, score_eg's A C G T) is made differentiable by embedding
   each position as x[pos] @ E[tokens of that position's case]: channel b reads base b IN THE REFERENCE BASE'S CASE.
   That is the authors' saliency (ntv3_tools/saliency.py: gradient w.r.t. the one-hot token, read at A C G T in the
   reference case, centred, kept at the reference base), and E2GScore's mean_subtract + reference-channel selection
   is the same reduction. N and IUPAC rows are all-zero in `x`; they embed as N or n, as the authors' docs say to map
   IUPAC codes before tokenizing (this hg38 has none), and their gradient is zero.

3. OUTPUT SPACE. Predictions are in the training-scaled space. `to_signal` undoes it per track, per position, before
   any sum: x = where(y > 10, (y + 10)^2 / 40, y); x^(1 / 0.75) for RNA-seq tracks; x * track mean (the formula in
   track_metadata.json's target_scaling). `forward` returns signal units, so configs set inverse_transform: false and
   the meta declares scalar_is_squashed: False, as AlphaGenome does. Track means and RNA flags are per-track columns.

4. TWO GRIDS. score_eg's bins index the 393,216-bp OUTPUT grid; the decoder works on the INPUT grid. Window position =
   bin + meta.crop_bins (327,680).

TRACKS. `TRACK_SAMPLES` lists samples by NAME; indices come from track_metadata.json at load, and stranded pairs are
never assumed to sit in + then - order (RNA-seq pairs are M then P, CAGE pairs P then M). The rule is the Borzoi arms':
stranded, untreated, whole-cell tracks of the cell type. NTv3's ids are the same ENCODE experiments and FANTOM groups:
  CAGE K562        CNhs11250, CNhs12334 (Borzoi 306/307, 872/873)
  CAGE astrocytes  CNhs10864 cortex, CNhs11321 cerebellum (Borzoi 188/189, 396/397)
  RNA  K562        8 of Borzoi's 10 experiments; ENCSR000AEO and ENCSR000CPH are not in NTv3
  RNA  astrocytes  ENCSR129VBC, ENCSR233IJT; Borzoi's third, ENCSR920UAO (truncated ENCODE signal), is not in NTv3
ENCSR637VLS HAS SWAPPED STRAND LABELS, as Borzoi's 7077/7078 has (ENCODE's plus/minus signal files for that
forward-stranded library): its declared sense track reads 2^-4 to 2^-14 of its partner on every housekeeping gene
tested. It is kept as declared so that the K562 RNA-seq arm is built as the preprint's Figure 2 Borzoi arm is; inside
the mean it is a near-zero track, so the log readout shifts by a near-constant and 7 of the 8 experiments carry the
signal.

THE GRADIENT IS EXACT AND FITS ANYWHERE. The chain rule is split at the encoder outputs, the scheme of
backend_alphagenome_lean on the authors' modules:
  A  no-grad encoder over the window in tiles (halo 2,048 bp > receptive field ~640 bp): the 128 bp trunk input and the
     U-Net skips around the readout positions (addons/regions.py: decoder regions <= 16 kb + 2,048 bp halo > decoder
     RF 762 bp);
  B  the tower with grad (each layer checkpointed); each decoder region and the sliced head at its readout positions,
     with grad to the trunk output and skips, giving each region's cotangents of the linear readout T (skips and their
     cotangents live on the host on small cards); U = f(T), so they are scaled by dU/dT in closed form once T is known,
     and the trunk's are pulled back through the tower;
  C  the encoder again, tile by tile with grad, each tile's exact outputs contracted with B's cotangents and
     back-propagated to the tile's one-hot; every encoder output belongs to one tile's interior, so the sum is dU/dx.
The torch gene scalar is compared with score_eg's numpy GENE-SCALAR on every gene (regions.scalar_gate), and a
non-finite gradient raises.

Gates: tests/test_ntv3_backend.py (no weights: tiny random model built from the authors' classes; tiled == full forward,
lean gradient == full autograd == fp64 central differences) and tests/weights/check_ntv3_backend.py (real weights).
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import types
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np

import score_eg as S
from backends_shared import file_sha256, pin_fp32
from regions import plan_regions, scalar_gate

REPO = "InstaDeepAI/NTv3_tracks_1mb"
REVISION = "918840670b845713388bbfe09853d55fa0947078"
CODE_REPO = "InstaDeepAI/NTv3_pretrained"
CODE_REVISION = "6966543e5a342b7d6739397447234bc96e99fe3d"
SHA256 = {
    "model.safetensors": "b3f1e096fd0da725170a1d330347da5a9f72ba57552931cf8c79617ed7fe87a3",
    "config.json": "4d5f61b9b5d104e34fec06370f979dcd2f4c6b093838bd5f0827718d61cb0a91",
    "track_metadata.json": "dce5aa233b1b376adca25f00d0847d9a2a446e23e72cc268d8acee18353b164d",
    "vocab.json": "22c2d7d535b33e4b4813d8294b48fb5f1a5938319afea5668c81a78c9af0fb4f",
    "modeling_ntv3.py": "e6744bed1b2fdc3e145cf6674f0c1d2cbb084fcfc0faf43313c2944d46f858af",
    "configuration_ntv3.py": "d3314c5c61db98a3ece93c2ab02d3d35c0c42730cca311971e94be2d166536ab",
}
N_PARAMETERS = 711_256_680

#: (assay, cell_type) -> samples. See the module docstring; indices are resolved from track_metadata.json by name.
TRACK_SAMPLES: Dict[Tuple[str, str], Tuple[str, ...]] = {
    ("cage", "k562"): ("CNhs11250", "CNhs12334"),
    ("rnaseq", "k562"): ("ENCSR000AEL", "ENCSR000AEM", "ENCSR000AEN", "ENCSR109IQO",
                         "ENCSR615EEK", "ENCSR637VLS", "ENCSR792OIJ", "ENCSR885DVH"),
    ("cage", "astrocytes"): ("CNhs10864", "CNhs11321"),
    ("rnaseq", "astrocytes"): ("ENCSR129VBC", "ENCSR233IJT"),
}

#: Official vocab.json: A6 T7 C8 G9 N10, a11 t12 c13 g14 n15. Order here is score_eg's channel order, A C G T.
TOK_UPPER = (6, 8, 9, 7)
TOK_LOWER = (11, 13, 14, 12)
TOK_N = (10, 15)                 # upper, lower
ALIGN = 128

#: Encoder tile halo, a multiple of 128 beyond the encoder's receptive field (about 640 bp each side: the stem, six
#: blocks of two width-5 convolutions and the max-pools between them), so every tile's interior is exact.
ENC_HALO = 2048
TILE_A = int(os.environ.get("SCORE_EG_NTV3_TILE_A", str(1 << 16)))       # no-grad encoder tile


def track_names(key: Tuple[str, str]) -> List[str]:
    """Every + track, then every - track, in sample order. `positional_strands` is the same order."""
    samples = TRACK_SAMPLES[key]
    return [s + "_P" for s in samples] + [s + "_M" for s in samples]


def positional_tracks() -> Dict[Tuple[str, str], Tuple[int, ...]]:
    return {k: tuple(range(2 * len(v))) for k, v in TRACK_SAMPLES.items()}


def positional_strands() -> Dict[Tuple[str, str], Dict[int, str]]:
    return {k: {i: ("+" if i < len(v) else "-") for i in range(2 * len(v))} for k, v in TRACK_SAMPLES.items()}


def resolve_dirs(root: Optional[str] = None) -> Tuple[str, str]:
    """(model dir, code dir) of the pinned revisions under `root`, by default $NTV3_WEIGHTS (scripts/fetch_ntv3.py
    fills it). No download: the weights are gated, so a miss is an instruction."""
    root = root or os.environ.get("NTV3_WEIGHTS")
    fetch = ("The weights are gated: with a Hugging Face login that has access, run  python3 scripts/fetch_ntv3.py "
             "--root <dir>  and set NTV3_WEIGHTS=<dir>.")
    if not root:
        raise S.ConfigError("NTV3_WEIGHTS is not set. " + fetch)
    model_dir = os.path.join(root, "NTv3_tracks_1mb", REVISION)
    code_dir = os.path.join(root, "NTv3_pretrained", CODE_REVISION)
    if not (os.path.isfile(os.path.join(model_dir, "model.safetensors"))
            and os.path.isfile(os.path.join(code_dir, "modeling_ntv3.py"))):
        raise S.ConfigError(f"the pinned NTv3 files are not under NTV3_WEIGHTS={root}. " + fetch)
    return model_dir, code_dir


def load_official(code_dir: str) -> types.SimpleNamespace:
    """The authors' two files, imported by path under private names, with their hashes checked first.

    `modeling_ntv3` imports PreTrainedModel / ModelOutput / PretrainedConfig for its Hugging Face wrappers, which this
    backend does not use: where `transformers` is missing, a stub stands in for those names only.
    """
    for f in ("modeling_ntv3.py", "configuration_ntv3.py"):
        got = file_sha256(os.path.join(code_dir, f))
        if got != SHA256[f]:
            raise S.ConfigError(f"{code_dir}/{f}: sha256 {got}, expected {SHA256[f]}")
    if importlib.util.find_spec("transformers") is None and "transformers" not in sys.modules:
        import torch
        tf = types.ModuleType("transformers")
        tf.PreTrainedModel = torch.nn.Module
        tf.PretrainedConfig = object
        tu = types.ModuleType("transformers.utils")
        tu.ModelOutput = dict
        tf.utils = tu
        sys.modules["transformers"] = tf
        sys.modules["transformers.utils"] = tu

    def _load(name: str, fname: str):
        spec = importlib.util.spec_from_file_location(name, os.path.join(code_dir, fname))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    # modeling_ntv3 falls back to `from configuration_ntv3 import ...` outside a package, so that name is registered.
    conf = _load("configuration_ntv3", "configuration_ntv3.py")
    model = _load("modeling_ntv3_official", "modeling_ntv3.py")
    return types.SimpleNamespace(modeling=model, configuration=conf)


class NTv3Engine:
    """The authors' inner model as exact stages: tiled encoder, tower, decoder regions, sliced head, lean gradient.

    Holds no sequence and no score_eg state, so the tests can run it on a tiny random model in fp64.
    `net` is `modeling_ntv3._NTv3WithHeads` in eval mode, parameters frozen. `cols`, `mean`, `is_rna` describe the kept
    head columns. Output positions are window positions; the backend adds the crop.
    """

    def __init__(self, official, net, species_id: int, cols: Sequence[int], mean: np.ndarray, is_rna: np.ndarray,
                 *, device: str = "cpu", tile_a: int = TILE_A, tile_c: int = 1 << 14, enc_halo: int = ENC_HALO,
                 q_chunk: Optional[int] = None, skips_on_host: bool = False):
        import torch
        self.torch, self.official, self.net, self.device = torch, official, net, device
        self.dtype = next(net.parameters()).dtype
        if net.config.conditions_dims:
            raise S.ConfigError("this checkpoint's trunk is species-conditioned; NTv3Engine assumes it is not")
        for v in (tile_a, tile_c):
            if v < ALIGN or v % ALIGN:
                raise S.ConfigError(f"NTv3 tiles (SCORE_EG_NTV3_TILE_A, _TILE_C) must be positive multiples of "
                                    f"{ALIGN} bp, got {v}")
        if enc_halo % ALIGN:
            raise ValueError("the encoder halo must be a multiple of 128")
        if q_chunk is not None and q_chunk < 1:
            raise S.ConfigError(f"SCORE_EG_NTV3_Q_CHUNK={q_chunk}: a query chunk is at least one position")
        self.tile_a, self.tile_c, self.enc_halo = tile_a, tile_c, enc_halo
        self.q_chunk, self.skips_on_host = q_chunk, skips_on_host
        self.cols = torch.as_tensor(np.asarray(cols, dtype=np.int64), device=device)
        self.mean = torch.as_tensor(np.asarray(mean, dtype=np.float64), dtype=self.dtype, device=device)
        self.is_rna = torch.as_tensor(np.asarray(is_rna, dtype=bool), device=device)
        ids = torch.as_tensor([int(species_id)], device=device)
        with torch.no_grad():
            self.cond = net.embed_conditions([ids])
        self.stats = {"regions": 0, "genes": 0}

    # ------------------------------------------------------------------ inputs
    def embed(self, x, lower, n_mask):
        """x (1, L, 4) -> (1, L, token_embed_dim): the token embedding, linear in x, in each position's case."""
        torch = self.torch
        E = self.net.embed_layer.weight
        up = torch.as_tensor(TOK_UPPER, device=E.device)
        lo = torch.as_tensor(TOK_LOWER, device=E.device)
        emb = torch.where(lower[None, :, None], x @ E[lo], x @ E[up])
        if bool(n_mask.any()):
            e_n = torch.where(lower[None, :, None], E[TOK_N[1]], E[TOK_N[0]])
            emb = torch.where(n_mask[None, :, None], e_n, emb)
        return emb

    # ------------------------------------------------------------------ encoder (official forward, up to the tower)
    def encode(self, emb):
        """(1, L, E) -> (trunk input (1, L/128, D), {bin size: skip (1, L/bin, C)})."""
        net, max_pool = self.net, self.official.modeling.max_pool
        x = net.stem(emb)
        levels = {1: x}
        x = max_pool(x, 2)
        for i, block in enumerate(net.encoder_blocks):
            x = block(x)
            levels[2 ** (i + 1)] = x
            x = max_pool(x, 2)
        return x, levels

    def encode_tiled(self, x_np, lower, n_mask, regions):
        """No-grad encoder over the window. Skips are kept only inside the decoder regions."""
        torch = self.torch
        L = x_np.shape[0]
        trunk_in, skips = None, []
        skip_dev = "cpu" if self.skips_on_host else self.device
        for s in range(0, L, self.tile_a):
            e = min(L, s + self.tile_a)
            u, v = max(0, s - self.enc_halo), min(L, e + self.enc_halo)
            xt = torch.as_tensor(np.ascontiguousarray(x_np[u:v]), dtype=self.dtype, device=self.device).unsqueeze(0)
            with torch.no_grad():
                tr, lv = self.encode(self.embed(xt, lower[u:v], n_mask[u:v]))
            if trunk_in is None:
                trunk_in = torch.empty(1, L // ALIGN, tr.shape[2], device=self.device, dtype=tr.dtype)
                skips = [{k: torch.empty(1, (r[1] - r[0]) // k, t.shape[2], device=skip_dev, dtype=t.dtype)
                          for k, t in lv.items()} for r in regions]
            trunk_in[:, s // ALIGN:e // ALIGN] = tr[:, (s - u) // ALIGN:(e - u) // ALIGN]
            for (a, b, _lo, _hi, _p), buf in zip(regions, skips):
                lo, hi = max(a, s), min(b, e)
                if lo < hi:
                    for k, t in lv.items():
                        buf[k][:, (lo - a) // k:(hi - a) // k] = t[:, (lo - u) // k:(hi - u) // k].to(skip_dev)
            del tr, lv, xt
        return trunk_in, skips

    # ------------------------------------------------------------------ tower
    def _mha(self, blk, x):
        """`GQABlock.forward` with the attention done in query chunks, so the 8 x 8,192 x 8,192 weights need not be
        held at once. The padding mask is omitted: this backend never passes pad tokens, so it is all True."""
        torch, M = self.torch, self.official.modeling
        from torch.utils.checkpoint import checkpoint
        b, s, _ = x.shape
        h = blk.norm_in(x)
        q = blk.norm_q(blk.q_layer(h).view(b, s, blk.attention_heads, -1))
        k = blk.norm_k(blk.k_layer(h).view(b, s, blk.num_kv_heads, -1))
        v = blk.norm_v(blk.v_layer(h).view(b, s, blk.num_kv_heads, -1))
        inv = M.build_rope_inv_freq(blk.key_size, device=x.device)
        q, k = M.apply_rope(q, inv), M.apply_rope(k, inv)
        group = blk.attention_heads // blk.num_kv_heads
        q = q.transpose(1, 2)
        k = k.transpose(1, 2).repeat_interleave(group, dim=1)
        v = v.transpose(1, 2).repeat_interleave(group, dim=1)
        scale = 1.0 / math.sqrt(blk.key_size)

        def attend(qc, kt, vt):
            w = torch.softmax(torch.matmul(qc, kt.transpose(-2, -1)) * scale, dim=-1)
            return torch.matmul(w, vt)

        if self.q_chunk is None or self.q_chunk >= s or not torch.is_grad_enabled():
            c = self.q_chunk or s
            y = torch.cat([attend(q[:, :, i:i + c], k, v) for i in range(0, s, c)], dim=2)
        else:
            c = self.q_chunk
            y = torch.cat([checkpoint(attend, q[:, :, i:i + c], k, v, use_reentrant=False)
                           for i in range(0, s, c)], dim=2)
        y = y.transpose(1, 2).reshape(b, s, -1)
        return blk.norm_out(blk.linear_embedding(y))

    def _layer(self, i, x):
        x = x + self._mha(self.net.mha_blocks[i], x)
        return x + self.net.mlp_blocks[i](x)

    def tower(self, x):
        """(1, S, D) -> trunk output, after the final norm. Each layer checkpointed when grad is on."""
        torch = self.torch
        from torch.utils.checkpoint import checkpoint
        for i in range(self.net.config.num_layers):
            x = checkpoint(self._layer, i, x, use_reentrant=False) if torch.is_grad_enabled() else self._layer(i, x)
        return self.net.final_norm(x)

    # ------------------------------------------------------------------ decoder + head
    def to_signal(self, y):
        """Scaled head output -> signal units, per track (track_metadata.json target_scaling)."""
        torch = self.torch
        x = torch.where(y > 10, (y + 10) ** 2 / 40, y)
        x = torch.where(self.is_rna, x ** (1.0 / 0.75), x)
        return x * self.mean

    def decode_region(self, trunk_slice, skips, idx):
        """Decoder over a region, head at `idx` (positions within the region). Returns (n, T), signal units."""
        x = trunk_slice
        for i, block in enumerate(self.net.decoder_blocks):
            x = block(x, skips[2 ** (self.net.config.num_downsamples - i)])
        y = self.net.bigwig_head(x[:, idx], self.cond, None, track_indices=self.cols)
        return self.to_signal(y[0])

    def _idx(self, pos, a):
        return self.torch.as_tensor(np.asarray(pos) - a, dtype=self.torch.long, device=self.device)

    def _sk(self, buf, grad=False):
        out = {k: t.to(self.device) for k, t in buf.items()}
        return {k: t.requires_grad_(True) for k, t in out.items()} if grad else out

    # ------------------------------------------------------------------ the two entry points
    def predict(self, x_np, lower, n_mask, positions) -> np.ndarray:
        """Signal at sorted unique window `positions`: (n, T), the kept tracks."""
        torch = self.torch
        regions = plan_regions(np.asarray(positions, dtype=np.int64), x_np.shape[0])
        with torch.no_grad():
            trunk_in, skips = self.encode_tiled(x_np, lower, n_mask, regions)
            trunk = self.tower(trunk_in)
            ys = [self.decode_region(trunk[:, a // ALIGN:b // ALIGN], self._sk(buf), self._idx(pos, a))
                  for (a, b, _l, _h, pos), buf in zip(regions, skips)]
        return torch.cat(ys, dim=0).cpu().numpy()

    def gradient(self, x_np, lower, n_mask, positions, track_w: np.ndarray, log_scalar: bool, log_base: str,
                 pseudocount: float, log_eps: float):
        """dU/dx (L, 4) of U = log(sum_positions sum_tracks w_t signal + pseudocount + eps), or the un-logged sum.

        Returns (gradient, signal at positions (n, T), U as computed here)."""
        torch = self.torch
        L = x_np.shape[0]
        regions = plan_regions(np.asarray(positions, dtype=np.int64), L)
        self.stats["regions"] += len(regions)
        self.stats["genes"] += 1
        wt = torch.as_tensor(np.asarray(track_w, dtype=np.float64), dtype=self.dtype, device=self.device)

        # A: cached encoder outputs
        trunk_in, skips = self.encode_tiled(x_np, lower, n_mask, regions)

        # B: tower with grad; each region's readout and cotangents; U = f(T), so T's cotangents need only dU/dT
        t_in = trunk_in.requires_grad_(True)
        with torch.enable_grad():
            trunk = self.tower(t_in)
        g_out = torch.zeros_like(trunk)
        g_sk: List[Dict[int, Any]] = []
        ys = []
        for (a, b, _l, _h, pos), buf in zip(regions, skips):
            tr = trunk[:, a // ALIGN:b // ALIGN].detach().requires_grad_(True)
            sk = self._sk(buf, grad=True)
            with torch.enable_grad():
                sig = self.decode_region(tr, sk, self._idx(pos, a))
                t_r = (sig * wt).sum()
            keys = list(sk)
            grads = torch.autograd.grad(t_r, [tr] + [sk[k] for k in keys], allow_unused=True)
            g_out[:, a // ALIGN:b // ALIGN] += grads[0]
            g_sk.append({k: g.detach().to("cpu" if self.skips_on_host else self.device)
                         for k, g in zip(keys, grads[1:]) if g is not None})
            ys.append(sig.detach().cpu().numpy())
            del tr, sk, sig, t_r, grads
        y_np = np.concatenate(ys, axis=0)
        total = float((y_np.astype(np.float64) * np.asarray(track_w, dtype=np.float64)).sum())
        if log_scalar:
            arg = total + pseudocount + log_eps
            u_t = math.log2(arg) if log_base == "2" else math.log(arg)
            dudt = 1.0 / arg / (math.log(2.0) if log_base == "2" else 1.0)
        else:
            u_t, dudt = total, 1.0
        g_trunk, = torch.autograd.grad(trunk, t_in, grad_outputs=g_out * dudt)
        for gbuf in g_sk:
            for gk in gbuf.values():
                gk *= dudt
        del trunk, t_in, trunk_in, skips, g_out

        # C: input gradient, tile by tile
        g = np.zeros((L, 4), dtype=np.float64 if self.dtype == torch.float64 else np.float32)
        for s in range(0, L, self.tile_c):
            e = min(L, s + self.tile_c)
            u0, v0 = max(0, s - self.enc_halo), min(L, e + self.enc_halo)
            xt = torch.as_tensor(np.ascontiguousarray(x_np[u0:v0]), dtype=self.dtype, device=self.device).unsqueeze(0)
            xt.requires_grad_(True)
            with torch.enable_grad():
                tr, lv = self.encode(self.embed(xt, lower[u0:v0], n_mask[u0:v0]))
                dot = (tr[:, (s - u0) // ALIGN:(e - u0) // ALIGN] * g_trunk[:, s // ALIGN:e // ALIGN]).sum()
                for (a, b, _l, _h, _p), gbuf in zip(regions, g_sk):
                    lo, hi = max(a, s), min(b, e)
                    if lo < hi:
                        for k, gk in gbuf.items():
                            dot = dot + (lv[k][:, (lo - u0) // k:(hi - u0) // k]
                                         * gk[:, (lo - a) // k:(hi - a) // k].to(self.device)).sum()
            gx, = torch.autograd.grad(dot, xt)
            g[u0:v0] += gx[0].cpu().numpy()
            del tr, lv, dot, gx, xt
        return g, y_np, u_t


class NTv3Backend(S.Backend):
    """NTv3_tracks_1mb. Forward and input gradients; one checkpoint. Track indices in the meta are POSITIONAL."""

    IMPLEMENTS: FrozenSet[str] = frozenset({"forward", "scalar_gradient"})
    capability_note = "NTv3: forward and input gradients only; attention capture is not implemented."
    SMALL_GPU_GIB = float(os.environ.get("SCORE_EG_NTV3_SMALL_GPU_GIB", "24"))
    MIN_SOFT_MASK = 0.05

    def __init__(self, meta, theta: Dict[str, Any], *, fasta: Optional[str] = None, device: str = "cuda"):
        import torch
        self.meta, self._torch, self.device, self.fasta = meta, torch, device, fasta
        if theta["replicates"] != 1:
            raise S.ConfigError("NTv3_tracks_1mb is one checkpoint: set replicates: 1")
        self.key = (theta["assay"], theta["cell_type"])
        if self.key not in TRACK_SAMPLES:
            raise S.ConfigError(f"backend_ntv3 has no track set for {self.key}; known: {sorted(TRACK_SAMPLES)}")
        if theta["inverse_transform"]:
            raise S.ConfigError("inverse_transform=true is not implementable on NTv3: forward already returns signal "
                                "units (the un-scaling is per track, see backend_ntv3.to_signal).")
        if theta["tta"] != "none":
            raise S.ConfigError("backend_ntv3 maps the soft mask for the forward reference window only; tta=none.")
        if theta["track_agg"] not in ("sum", "mean"):
            raise S.ConfigError(f"track_agg={theta['track_agg']!r}: use sum or mean")
        self._theta_scalar = {"track_agg": theta["track_agg"], "log_scalar": bool(theta["log_scalar"]),
                              "pseudocount": float(S.FROZEN_PSEUDOCOUNT), "log_base": meta.log_base}
        if S.FROZEN_BIN_AGG != "sum":
            raise S.ConfigError("backend_ntv3's closed-form cotangent assumes the readout bins are summed")
        self._precision = pin_fp32(torch, device)

        self.model_dir, self.code_dir = resolve_dirs()
        self.official = load_official(self.code_dir)
        for f in ("config.json", "track_metadata.json", "vocab.json", "model.safetensors"):
            got = file_sha256(os.path.join(self.model_dir, f))
            if got != SHA256[f]:
                raise S.ConfigError(f"{self.model_dir}/{f}: sha256 {got}, expected {SHA256[f]}")
        weights = os.path.join(self.model_dir, "model.safetensors")

        with open(os.path.join(self.model_dir, "config.json")) as fh:
            cfg = json.load(fh)
        with open(os.path.join(self.model_dir, "track_metadata.json")) as fh:
            self.track_meta = json.load(fh)
        self.net = build_net(self.official, cfg["ntv3"], weights)
        self.net.to(device)

        names = list(self.track_meta["bigwigs_per_file_assembly"]["hg38"])
        self.track_ids = track_names(self.key)
        self.absolute_tracks = [names.index(t) for t in self.track_ids]
        mean = np.asarray(self.track_meta["track_means_per_file_assembly"]["hg38"], dtype=np.float64)
        rna = np.asarray(self.track_meta["rna_seq_per_file_assembly"]["hg38"], dtype=bool)
        if self.key[0] == "rnaseq" and not rna[self.absolute_tracks].all():
            raise S.ConfigError(f"{self.key}: track_metadata does not flag every track as RNA-seq")
        if self.key[0] == "cage" and rna[self.absolute_tracks].any():
            raise S.ConfigError(f"{self.key}: track_metadata flags a CAGE track as RNA-seq")
        if tuple(meta.tracks[self.key]) != tuple(range(len(self.track_ids))):
            raise S.ConfigError(f"NTV3_META.tracks[{self.key}] must be positional, 0..{len(self.track_ids) - 1}")
        keep = float(self.track_meta["keep_target_center_fraction"])
        crop = int((1.0 - keep) * meta.seq_len) // 2
        if crop != meta.crop_bins or meta.seq_len - 2 * crop != meta.n_bins:
            raise S.ConfigError(f"crop {crop} from keep_target_center_fraction {keep} != meta.crop_bins {meta.crop_bins}")

        total = 0.0
        if str(device).startswith("cuda") and torch.cuda.is_available():
            total = torch.cuda.get_device_properties(torch.device(device)).total_memory / 2 ** 30
        small = 0.0 < total < self.SMALL_GPU_GIB
        big = total > 0.0 and not small                       # the CPU and small cards take the smaller tiles
        tile_c = int(os.environ.get("SCORE_EG_NTV3_TILE_C") or ((1 << 16) if big else (1 << 14)))
        q_chunk = int(os.environ.get("SCORE_EG_NTV3_Q_CHUNK") or 0) or (None if big else 1024)
        self.engine = NTv3Engine(self.official, self.net, self.track_meta["species_vocabulary"]["human"],
                                 self.absolute_tracks, mean[self.absolute_tracks], rna[self.absolute_tracks],
                                 device=device, tile_c=tile_c, q_chunk=q_chunk, skips_on_host=small)
        self._fa = None
        self._win = None
        self.gate_worst = 0.0
        self.n_forward = 0
        self.n_gradient = 0
        self.soft_mask_sum = 0.0
        self.n_windows = 0

    # ------------------------------------------------------------------ the soft mask
    def _read_case(self, chrom: str, start: int, length: int) -> str:
        """The window with case kept, N-padded past a contig end exactly as score_eg._reference_seq."""
        if not self.fasta:
            raise S.ConfigError("backend_ntv3 needs --fasta (soft-masked hg38)")
        if self._fa is None:
            import pyfaidx
            self._fa = pyfaidx.Fasta(self.fasta, as_raw=True, sequence_always_upper=False)
        n = len(self._fa[chrom])
        lo, hi = max(0, start), min(n, start + length)
        seq = self._fa[chrom][lo:hi] if hi > lo else ""
        if start < 0:
            seq = "N" * (-start) + seq
        if start + length > n:
            seq = seq + "N" * (start + length - n)
        return seq[:length]

    def note_window(self, chrom: str, start: int, length: int, x: np.ndarray) -> None:
        """Called by ntv3_register's one_hot wrapper, right after score_eg built `x` for this window."""
        seq = self._read_case(chrom, start, length)
        ref = S._reference_seq(chrom, start, length)
        if seq.upper() != ref:
            raise RuntimeError(f"{chrom}:{start}+{length}: the case-preserving read differs from score_eg's sequence")
        raw = np.frombuffer(seq.encode("latin-1"), dtype=np.uint8)
        lower = raw >= ord("a")
        n_mask = x.sum(axis=1) == 0
        frac = float(lower[~n_mask].mean()) if (~n_mask).any() else 1.0
        if (~n_mask).mean() >= 0.5 and frac < self.MIN_SOFT_MASK:
            raise S.ConfigError(f"{self.fasta}: only {frac:.3%} of {chrom}:{start}+{length} is lowercase. NTv3 needs a "
                                "SOFT-MASKED FASTA (UCSC-style); an upper-case genome would silently change the input.")
        self.soft_mask_sum += frac
        self.n_windows += 1
        t = self._torch
        self._win = dict(x=x, lower=t.as_tensor(lower, device=self.device),
                         n_mask=t.as_tensor(n_mask, device=self.device))

    def _case_for(self, x: np.ndarray, allow_edits: bool):
        """(lower, n_mask) of the noted window. `x` must be that window's reference, or (ISM) a small edit of it."""
        if self._win is None:
            raise RuntimeError("backend_ntv3 was handed a sequence before note_window: import ntv3_register")
        ref = self._win["x"]
        if x is ref:
            return self._win["lower"], self._win["n_mask"]
        if x.shape != ref.shape:
            raise RuntimeError(f"input {x.shape} does not match the noted window {ref.shape}")
        changed = np.flatnonzero((x != ref).any(axis=1))
        if changed.size and (not allow_edits or changed[-1] - changed[0] > 0.02 * x.shape[0]):
            raise RuntimeError(f"input differs from the noted window at {changed.size} positions, span "
                               f"{changed[-1] - changed[0]}: the soft mask would be misaligned")
        return self._win["lower"], self._win["n_mask"]

    # ------------------------------------------------------------------ Backend API
    @staticmethod
    def _check_replicate(replicate: Any) -> None:
        if replicate not in (1, "1", "ENSEMBLE"):
            raise ValueError(f"NTv3_tracks_1mb is one checkpoint; replicate={replicate!r}")

    def forward(self, x: np.ndarray, replicate: Any) -> np.ndarray:
        """x (1,048,576, 4) -> (393,216, T): the kept tracks over the predicted region, signal units."""
        self._check_replicate(replicate)
        lower, n_mask = self._case_for(x, allow_edits=True)
        pos = self.meta.crop_bins + np.arange(self.meta.n_bins)
        y = self.engine.predict(x, lower, n_mask, pos)
        self.n_forward += 1
        want = (self.meta.n_bins, len(self.track_ids))
        assert y.shape == want, f"forward must return {want}, got {y.shape}"
        return y

    def scalar_gradient(self, x: np.ndarray, replicate: Any, scalar_fn: Callable[[np.ndarray], float]) -> np.ndarray:
        """d scalar_fn(forward(x)) / dx, (1,048,576, 4), RAW (not grad * input).

        Only at the noted reference window: the soft mask is aligned to it, so a method that differentiates at any
        other input is refused here."""
        self._check_replicate(replicate)
        bins = np.asarray(sorted(set(int(b) for b in getattr(scalar_fn, "bins", ()))), dtype=np.int64)
        kept = list(getattr(scalar_fn, "tracks", ()))
        if not bins.size:
            raise S.ConfigError("gene_scalar_fn advertised no readout bins")
        if not kept:
            raise S.ConfigError("the strand mask removed every track")
        lower, n_mask = self._case_for(x, allow_edits=False)
        tt = self._theta_scalar
        n_tracks = len(self.track_ids)
        wv = np.zeros(n_tracks, dtype=np.float64)
        wv[kept] = (1.0 / len(kept)) if tt["track_agg"] == "mean" else 1.0
        g, y_np, u_t = self.engine.gradient(x, lower, n_mask, bins + self.meta.crop_bins, wv, tt["log_scalar"],
                                            tt["log_base"], tt["pseudocount"], S.LOG_EPS)
        if not np.isfinite(g).all():
            raise RuntimeError(f"non-finite NTv3 gradient: {(~np.isfinite(g)).sum():,} entries")
        scalar_gate(self, scalar_fn, bins, y_np, u_t)
        self.n_gradient += 1
        assert g.shape == (self.meta.seq_len, 4), g.shape
        return g

    def provenance(self) -> dict:
        t = self._torch
        return {"backend": "NTv3 official modules, backend_ntv3.NTv3Backend",
                "repo": REPO, "revision": REVISION, "code_repo": CODE_REPO, "code_revision": CODE_REVISION,
                "sha256": dict(SHA256),
                "n_parameters": sum(p.numel() for p in self.net.parameters()), "torch": t.__version__,
                "precision": "fp32", "precision_flags": self._precision, "device": str(self.device),
                "track_ids": self.track_ids, "absolute_tracks": self.absolute_tracks,
                "species": "human", "soft_masked_input": True,
                "soft_mask_fraction_mean": self.soft_mask_sum / max(1, self.n_windows),
                "lean": {"tile_a": self.engine.tile_a, "tile_c": self.engine.tile_c, "enc_halo": self.engine.enc_halo,
                         "q_chunk": self.engine.q_chunk, "skips_on_host": self.engine.skips_on_host,
                         **self.engine.stats},
                "scalar_gate_worst_rel": self.gate_worst, "n_forward": self.n_forward, "n_gradient": self.n_gradient,
                "fasta": self.fasta}


def build_net(official, ntv3_cfg: Dict[str, Any], weights: str, dtype: str = "float32"):
    """`_NTv3WithHeads` from the config dict, with every tensor of `weights` loaded strictly; eval mode, frozen.

    Built on the meta device, so no 711 M random init. `assign=True` adopts the file's tensors. Strict loading is the
    gate against a silently random block; the parameter count must equal the model card's.
    """
    import torch
    from safetensors.torch import load_file
    cfg = official.configuration.NTv3TracksHeadsTorchConfig(**ntv3_cfg)
    with torch.device("meta"):
        net = official.modeling._NTv3WithHeads(cfg)
    state = {k[len("model."):]: v for k, v in load_file(weights).items() if k.startswith("model.")}
    net.load_state_dict(state, strict=True, assign=True)
    n = sum(p.numel() for p in net.parameters())
    if n != N_PARAMETERS:
        raise RuntimeError(f"{weights}: {n:,} parameters, the model card says {N_PARAMETERS:,}")
    if any(p.is_meta for p in net.parameters()) or any(b.is_meta for b in net.buffers()):
        raise RuntimeError("a tensor stayed on the meta device")
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    if dtype == "float64":
        net.double()
    return net
