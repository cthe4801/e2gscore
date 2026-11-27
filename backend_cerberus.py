"""
backend_cerberus.py -- Cerberus (Calico, 2026) as a score_eg backend: input gradients and forward passes of the eight-fold
ensemble. Registered by addons/cerberus_register.py.

THE MODEL. Kelley, Yuan, Huang & Linder (2026), "Cerberus: bidirectional state space blocks improve accuracy and
efficiency of regulatory sequence models"; code and weights from calico/baskerville `releases/cerberus` at commit
34bfe56 (BASKERVILLE_COMMIT). 786,432 bp in -> ConvDNA (pool 2) -> ConvTower (4 blocks, pool 2 each) -> 24,576
positions of 32 bp -> 8 HydraBlocks (bidirectional Mamba-2: mamba_ssm's Triton SSD scan and gated RMSNorm) -> one 1x1
`Final` head per species (human = head 0: norm -> SiLU -> Conv1d(k=1) -> softplus, 8,361 tracks). No attention, no
U-Net and NO CROP: `SeqNNMod.output_crop_bp` is 0, so the 24,576 output bins tile the whole input, where Borzoi predicts
only its central 16,352 of 16,384. Eight replicate models f0c0..f7c0, each trained with a different held-out fold;
score_eg replicate i is fold i-1, and the arms average all eight (`replicates: 8`; Borzoi and Flashzoi have 4).

The network is baskerville's own `SeqNN`, built from the release's params.json and loaded by `SeqNN.restore`
(strict=True) after each file's SHA-256 is checked against FOLD_SHA256. It is Calico's code, not a port, so there is no
port-parity question: baskerville's `hound_verify --family cerberus` checks the forward against the release's reference
outputs, and `tests/weights/check_cerberus_backend.py` checks the narrow head against Calico's full forward and the
gradient against an fp64 reference. Every geometry fact is read off the built model and checked against ModelMeta:
output_stride 32, output_crop_bp 0, 24,576 bins, a head 8,361 tracks wide, the trunk ConvDNA -> ConvTower -> HydraTower.

TRACKS (data/cerberus_targets_human.txt: the release's targets_human.txt, unmodified, SHA-256 pinned in TARGETS_SHA256;
Apache License 2.0, licenses/baskerville-Apache-2.0.txt; row order = head output order). Resolved BY RULE in
`cerberus_track_sets`, never pasted, and pinned in tests/test_cerberus_backend.py:
  ("cage", "k562")         FANTOM CAGE "chronic myelogenous leukemia cell line:K562": CNhs11250 and CNhs12334 (the
                           ENCODE replicate group Borzoi's table names by another member, CNhs12336) -- Borzoi's two
                           samples. Both strands.
  ("rnaseq", "k562")       Borzoi's ten ENCODE K562 RNA-seq files (BORZOI_META), by accession. Both strands.
  ("cage", "astrocytes")   Borzoi's rule: every bulk-FANTOM CAGE row naming "Astrocyte" -- cerebral cortex (CNhs11960)
                           and cerebellum (CNhs12117), BORZOI_META's two biosamples.
  ("rnaseq", "astrocytes") Borzoi's rule: every "RNA:astrocyte" row -- ENCFF849ELK (PGP1, iPSC-derived) and
                           ENCFF155PJH (Lonza). Cerberus has no row for Borzoi's third (UCSF primary NHA, ENCFF123BBC).
  ("cage", "astrocytes-plus-sc")  a second astrocyte CAGE variant: the two FANTOM samples plus Cerberus's ten
                           single-cell pseudobulk astrocyte CAGE samples (group cage-sc: L1.Astrocytes, L2.Astrocytes.0-8).
Strand from the identifier's +/- suffix, checked against strand_pair. Every set is stranded, so `strand_mask: auto`
reads the gene's own strand.

OUTPUT TRANSFORM. baskerville.dataset.untransform_preds, the "new" generation (params.json names no `untransform`):
a sum_sqrt track holds y = sqrt(x * scale + 1) - 1, inverted as ((y + 1)^2 - 1) / scale -- score_eg's `unsquash` "new"
branch with exponent 0.5 and no clip_soft. The table has no clip_soft column; its `clip` column is a hard clip of the
training targets, which cannot be inverted and which baskerville does not invert either. score_eg divides by `scale`
(coverage units, as for Borzoi); Calico's own `SeqNN.gradients` leaves it in (unscale=False). Every set here shares
one scale, so under `log_scalar` the two give the same gradient.

PRECISION. Calico's native precision, matched with the other models for fp32 scores: fp32 weights and activations, as
Calico's SeqNN runs by default (`mix_dtype` float32) and Murphy & Koo evaluated it; `backends_shared.pin_fp32` turns
TF32 off for cuDNN convolutions and torch matmuls, as for every backend; and the Hydra scan is Calico's own
Triton kernel run with TRITON_F32_DEFAULT=ieee, which this backend REQUIRES (it refuses to build without it).
mamba_ssm's 30 `tl.dot` calls name no precision, so on an Ampere-or-newer GPU Triton 3.6 would otherwise run them in
TF32 (`knobs.language.fp32_default or "tf32"`, triton/language/core.py). The variable is one of Triton's
cache-invalidating environment variables, so a kernel compiled under TF32 is never reused.

MEMORY. The weights are frozen, so no convolution saves its input, and the replicate state dicts (553 MB each) live on
the CPU and are swapped in, as for Borzoi (EG_GPU_REPLICATE_CACHE=1 keeps them on the GPU). params.json turns
`grad_checkpoint` on for the HydraTower only, and at 786,432 bp the activations ConvDNA and ConvTower save (norm,
activation and max-pool, 1.2-2.4 GB a tensor) pass 20 GiB on the gradient path before the HydraTower is reached. So on
the gradient path `_embs` turns every trunk block's per-layer, non-reentrant checkpoint on and also recomputes ConvDNA
whole (one non-reentrant torch checkpoint around it), whose full-length activations would otherwise stay alive through
the rest of the pass. Recomputation repeats the same forward, so no value changes. Off the gradient path every flag is
off: without a backward pass a checkpoint saves nothing. The first Hydra calls in a process run Triton's autotuner,
whose caught exceptions keep the call's activations alive in reference cycles; `_warm_up` runs it once at build, and
`forward` and `scalar_gradient` collect after a call that leaves more than 1 GiB behind (`_collect_autotune_garbage`).
On an RTX 6000 Ada (48 GB) one replicate's gradient takes 4.4-4.5 s (a forward, 1.6 s) and peaks at 10.8 GiB allocated
once a forward has run; as the process's first call it peaks at 13.8 GiB, and at 16.1 GiB without the ConvDNA
recomputation. Every input is 786,432 bp, so the peak is the same for every gene and arm. CERBERUS_GPU_CAP_GIB, when
set, caps this process's GPU memory (torch.cuda.set_per_process_memory_fraction), so a run that outgrows it stops in its
own process.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import backend_borzoi as BB
from backends_shared import file_sha256, pin_fp32

WEIGHTS = os.environ.get("CERBERUS_WEIGHTS", "")             # folder holding the release's params.json and f0c0..f7c0
#: the release's track table, shipped with this repository so that the model registers without its weights; every
#: Cerberus run resolves its track indices from it, so it is read only from here and a backend checks its hash
TARGETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "cerberus_targets_human.txt")
TARGETS_SHA256 = "5b6ca012517de02733b1a948fbe1a9f47e9961842ca62c1177b452cdff80fd1f"
BASKERVILLE_COMMIT = "34bfe56"
N_FOLDS = 8
#: SHA-256 of each fold's model_best.pth as gs://seqnn-share/cerberus/models serves it (the weights directory's
#: models/SHA256SUMS). Checked at load: a corrupt or different file fails before it scores anything.
FOLD_SHA256 = {
    0: "172e162ca2660887f107e183f4eaf38b537f813402627488fae0c53829519014",
    1: "26b043ec6eb8c77dffa5d193c9675ac2935ecb87cd264a19c8330ff7c25f85b3",
    2: "bfabf9d1ee570cb0cca58473996a9db94bd42435e3e5428efa7bb3eb8b4adf43",
    3: "a304f84d93505ed4b967e3b779adab3d639b29c4cc0d6981414d010658d3637b",
    4: "dc41749c09d7be547f3ab0a957d97a0781e43d22408adfa308afd59148ece7b8",
    5: "99690c29d675af23a992661969aac18fa1edcd6710cda42d8e3cea43b80c40dd",
    6: "79ead4130b98b01d6ebd7b486d47d36a27b0227cd7a8ffab2b82dc7bb57f6e1a",
    7: "dd89562d5fc65a3c3a8ee444c1ea81aacd44c78ea36a2ddcf03630bdb8c990c4",
}
TRUNK = ("ConvDNA", "ConvTower", "HydraTower")
#: The ten ENCODE files of BORZOI_META[("rnaseq", "k562")] (borzoi-pytorch targets.txt rows 6122-6129, 6230/6231,
#: 6464/6465, 7044/7045, 7077/7078, 7263/7264, 7390/7391), by accession; Cerberus names them identically.
BORZOI_K562_RNA = ("ENCFF980ZHM", "ENCFF132DVY", "ENCFF919EXM", "ENCFF552CYS", "ENCFF119ONM",
                   "ENCFF944XYT", "ENCFF585HTZ", "ENCFF544ZDA", "ENCFF312ZLI", "ENCFF278EZT")
K562_CAGE_DESC = "CAGE:chronic myelogenous leukemia cell line:K562"


def read_targets(path: Optional[str] = None) -> List[Dict[str, Any]]:
    """The track table as one dict per head output, `index` = the unnamed first column (= head position). The shipped
    table by default; `path` reads another, as the tests do."""
    path = path or TARGETS
    rows = []
    with open(path) as fh:
        for i, r in enumerate(csv.DictReader(fh, delimiter="\t")):
            r = dict(r)
            r["index"] = int(r.pop(""))
            if r["index"] != i:
                raise ValueError(f"{path}: row {i} carries index {r['index']}; the file must be in head order")
            rows.append(r)
    return rows


def _paired(sel: Sequence[Dict[str, Any]], what: str, n_samples: int) -> Tuple[int, ...]:
    """Both strands of every selected sample, ascending; each '+' row's strand_pair must be its '-' row."""
    by_id = {r["identifier"]: r for r in sel}
    bases = sorted({r["identifier"][:-1] for r in sel})
    if any(r["identifier"][-1] not in "+-" for r in sel):
        raise ValueError(f"{what}: an unstranded row was selected")
    if len(bases) != n_samples:
        raise ValueError(f"{what}: {len(bases)} samples ({bases}), expected {n_samples}")
    out = []
    for b in bases:
        p, m = by_id.get(b + "+"), by_id.get(b + "-")
        if p is None or m is None:
            raise ValueError(f"{what}: {b} lacks a strand")
        if int(p["strand_pair"]) != m["index"] or int(m["strand_pair"]) != p["index"]:
            raise ValueError(f"{what}: {b}'s strand_pair does not join its two rows")
        out += [p["index"], m["index"]]
    return tuple(sorted(out))


def cerberus_track_sets(path: Optional[str] = None):
    """(tracks, track_strand, transform_constants) for ModelMeta, by the rules in the module docstring."""
    rows = read_targets(path)
    cage_bulk = [r for r in rows if r["assay"] == "cage" and r["group"] == "fantom"]
    sets = {
        ("cage", "k562"): _paired([r for r in cage_bulk if r["description"].startswith(K562_CAGE_DESC)],
                                  "cage k562", 2),
        ("rnaseq", "k562"): _paired([r for r in rows if r["assay"] == "rna"
                                     and r["identifier"][:-1] in BORZOI_K562_RNA], "rnaseq k562", 10),
        ("cage", "astrocytes"): _paired([r for r in cage_bulk if "Astrocyte" in r["description"]],
                                        "cage astrocytes", 2),
        ("rnaseq", "astrocytes"): _paired([r for r in rows if r["assay"] == "rna"
                                           and r["description"] == "RNA:astrocyte"], "rnaseq astrocytes", 2),
    }
    sc = _paired([r for r in rows if r["assay"] == "cage" and r["group"] == "cage-sc"
                  and "Astrocytes" in r["description"]], "cage astrocytes single-cell", 10)
    sets[("cage", "astrocytes-plus-sc")] = tuple(sorted(sets[("cage", "astrocytes")] + sc))
    for idx in sets[("rnaseq", "k562")]:
        if rows[idx]["description"] != "RNA:K562":
            raise ValueError(f"row {idx} ({rows[idx]['identifier']}) is not an RNA:K562 track")
    strand = {i: rows[i]["identifier"][-1] for s in sets.values() for i in s}
    xform = {}
    for key, idx in sets.items():
        scales = {float(rows[i]["scale"]) for i in idx}
        stats = {rows[i]["sum_stat"] for i in idx}
        if len(scales) != 1 or stats != {"sum_sqrt"} or any(rows[i].get("clip_soft") for i in idx):
            raise ValueError(f"{key}: transform constants are not uniform sum_sqrt "
                             f"(scales {sorted(scales)}, sum_stat {sorted(stats)})")
        xform[key] = (scales.pop(), 0.5, None)          # (scale, exponent, clip_soft) for unsquash "new"
    return sets, strand, xform


class CerberusBackend(BB.BorzoiBackend):
    """`BorzoiBackend`'s interface and numerics (replicate swap, narrow head on the readout bins, the torch mirror of
    GENE-SCALAR and its gates, `forward`, `scalar_gradient`) over Calico's SeqNN. Only construction, the trunk, the
    head and the track table differ; see the module docstring."""

    IMPLEMENTS = frozenset({"forward", "scalar_gradient"})
    capability_note = "Cerberus has no attention: its sequence mixers are bidirectional Mamba-2 (Hydra) blocks"

    def __init__(self, meta, theta: Dict[str, Any], rho, device: str = "cuda",
                 weights: str = WEIGHTS, narrow_tracks: Optional[Sequence[int]] = None,
                 gate_deriv_samples: int = 4):
        # BorzoiBackend.__init__ is NOT called: it builds borzoi-pytorch's model. Every attribute that the inherited
        # forward, scalar_gradient and gates read is set here.
        import torch
        import score_eg
        if os.environ.get("TRITON_F32_DEFAULT") != "ieee":
            raise score_eg.ConfigError("TRITON_F32_DEFAULT must be 'ieee' before Triton compiles anything: otherwise "
                                       "the Hydra scan's fp32 matmuls run in TF32 (module docstring, PRECISION)")
        params_json = os.path.join(weights, "params.json")
        if not os.path.isfile(params_json):
            raise score_eg.ConfigError(
                f"Cerberus weights not found: no params.json in {weights or 'the working directory'}. Set "
                "CERBERUS_WEIGHTS to the folder requirements-cerberus.txt describes")
        if file_sha256(TARGETS) != TARGETS_SHA256:      # the table every track index was resolved from
            raise score_eg.ConfigError(f"{TARGETS} is not the release's track table (its SHA-256 differs from "
                                       "TARGETS_SHA256): restore it from the repository")
        from baskerville.seqnn import SeqNN

        import torch.utils.checkpoint  # noqa: F401  (used by _embs on the gradient path)
        self._precision = pin_fp32(torch, device)
        self._precision["triton_f32_default"] = os.environ["TRITON_F32_DEFAULT"]
        cap = os.environ.get("CERBERUS_GPU_CAP_GIB")             # optional per-process cap (MEMORY)
        if cap and str(device).startswith("cuda"):
            dev = torch.device(device)
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, float(cap) * 2**30 / torch.cuda.get_device_properties(idx).total_memory), idx)
        self._log_eps = score_eg.LOG_EPS
        self.meta, self.theta, self.rho, self.device = meta, theta, rho, device
        self.weights = weights
        self.gate_deriv_samples = int(gate_deriv_samples)
        self._torch = torch
        self._gate_rng = np.random.RandomState(0)
        self._gate_deriv_skipped = 0
        self._gate_worst_value = 0.0
        self._gate_worst_deriv = 0.0
        self._gate_checks = 0
        n_rep = int(theta["replicates"])
        if not 1 <= n_rep <= N_FOLDS:
            raise ValueError(f"replicates={n_rep}; Cerberus has {N_FOLDS} folds")
        self.checkpoints = tuple(os.path.join(weights, "models", f"f{k}c0", "model_best.pth") for k in range(N_FOLDS))

        with open(params_json) as fh:
            params = json.load(fh)["model"]
        self._params_sha256 = file_sha256(params_json)     # recorded: params.json defines the network
        # SeqNN builds itself on the current CUDA device and restore() loads onto it, so the target device is made
        # current for both.
        dev = torch.device(device)
        here = torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()
        with here, contextlib.redirect_stdout(io.StringIO()):  # SeqNN prints the whole module tree
            snn = SeqNN(params)
        m = snn.model
        names = tuple(d["name"] for d in m.trunk_def)
        if names != TRUNK:
            raise RuntimeError(f"trunk is {names}, expected {TRUNK}; _embs mirrors that sequence")
        n_bins = (snn.seq_length - 2 * m.output_crop_bp) // m.output_stride
        if (snn.seq_length, m.output_stride, m.output_crop_bp, n_bins) != (meta.seq_len, meta.bin_size, 0, meta.n_bins):
            raise RuntimeError(f"model geometry (seq {snn.seq_length}, stride {m.output_stride}, crop "
                               f"{m.output_crop_bp} bp, {n_bins} bins) disagrees with ModelMeta")
        fin = m.heads_cov[0][0]
        if type(fin).__name__ != "Final" or len(m.heads_cov[0]) != 1:
            raise RuntimeError("the human head is not a single `Final` block")
        self._fin = fin
        self._snn = snn
        self._weights_rec = []
        with here:
            self._load_fold(0)                                  # fold 0 = replicate 1, via Calico's own loader
        m = m.eval()        # load-bearing: BatchNorm throughout and dropout 0.08 in every Hydra block
        for p in m.parameters():
            p.requires_grad_(False)
        self.model = m.to(device)

        gpu_cache = os.environ.get("EG_GPU_REPLICATE_CACHE", "") == "1"
        cache_dev = device if gpu_cache else "cpu"
        self._replicate_cache_device = str(cache_dev)
        self._state: Dict[int, Any] = {1: {k: v.detach().clone().to(cache_dev)
                                           for k, v in self.model.state_dict().items()}}
        keys = set(self._state[1])
        for i in range(2, n_rep + 1):
            sd = self._read_fold(i - 1)
            if set(sd) != keys or any(sd[k].shape != self._state[1][k].shape for k in keys):
                raise RuntimeError(f"fold {i - 1}'s state dict does not match the model's")
            self._state[i] = {k: v.to(cache_dev) for k, v in sd.items()}
        self._loaded = 1

        self.n_tracks_total = int(fin.conv.out_channels)        # read off the model, never off the README
        n_rows = len(read_targets())
        if n_rows != self.n_tracks_total:
            raise RuntimeError(f"the track table has {n_rows} rows, the head {self.n_tracks_total} outputs")
        self._narrow = (tuple(sorted(set(int(t) for t in narrow_tracks)))
                        if narrow_tracks is not None else tuple(range(self.n_tracks_total)))
        if self._narrow and self._narrow[-1] >= self.n_tracks_total:
            raise ValueError(f"track index {self._narrow[-1]} is outside Cerberus's {self.n_tracks_total}-track head")
        self._narrow_t = torch.as_tensor(self._narrow, dtype=torch.long, device=device)
        self._buf = np.full((self.n_tracks_total, meta.n_bins), np.nan, dtype=np.float64)
        if str(device).startswith("cuda"):
            self._warm_up(meta.seq_len)

    def _warm_up(self, seq_len: int) -> None:
        """One no-grad trunk forward on a random one-hot sequence, then a collection, so that Triton's autotuner runs,
        and its garbage is freed, before the first gradient: inside a gradient that garbage stays alive for the whole
        call (13.8 GiB peak against 10.8 GiB; module docstring, MEMORY). The tuned kernel configurations are kept per
        shape for the process; nothing about this input is read."""
        torch = self._torch
        g = torch.Generator().manual_seed(0)
        x = torch.zeros(1, 4, seq_len)
        x[0, torch.randint(0, 4, (seq_len,), generator=g), torch.arange(seq_len)] = 1.0
        with torch.no_grad():
            self._embs(x.to(self.device))
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    # ---------------------------------------------------------------- weights
    def _check_file(self, fold: int) -> str:
        path = self.checkpoints[fold]
        got = file_sha256(path)
        if got != FOLD_SHA256[fold]:
            raise RuntimeError(f"{path}: SHA-256 {got} is not the pinned {FOLD_SHA256[fold]}")
        self._weights_rec.append({"replicate": fold + 1, "fold": f"f{fold}c0", "file": path, "sha256": got})
        return path

    def _load_fold(self, fold: int) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            self._snn.restore(self._check_file(fold), strict=True)

    def _read_fold(self, fold: int) -> Dict[str, Any]:
        """A fold's state dict exactly as `SeqNN.restore` would load it. The release's files carry neither the
        `_orig_mod.` prefix nor old-style `heads.` keys (checked here), so restore's key rewriting is the identity."""
        sd = self._torch.load(self._check_file(fold), map_location="cpu")
        if any("_orig_mod." in k for k in sd) or any(k.startswith("heads.") for k in sd):
            raise RuntimeError(f"fold {fold}: unexpected key format; restore() would rewrite these keys")
        return sd

    # ---------------------------------------------------------------- the network
    def _embs(self, t):
        """The trunk, as `SeqNNMod.forward` runs it for species 0 (human): ConvDNA and ConvTower take the species
        index (blocks.name_flag SPECIES_ARG_FLAG); ConvTower also returns its per-scale representations (CONV_RET_FLAG),
        which only a U-Net reads and Cerberus has none. Output (1, 1536, 24,576), channels first."""
        m = self.model
        grad = bool(t.requires_grad)
        for blk in m.trunk:      # checkpointing on the gradient path only (docstring, MEMORY)
            blk.grad_checkpoint = grad
        if grad:                 # ConvDNA also recomputed whole in the backward pass
            x = self._torch.utils.checkpoint.checkpoint(lambda u: m.trunk[0](u, 0), t, use_reentrant=False)
        else:
            x = m.trunk[0](t, 0)
        x, _ = m.trunk[1](x, 0)
        return m.trunk[2](x)

    def _head(self, e, tracks_t):
        """`Final` restricted to `tracks_t`: norm -> act -> Conv1d(k=1) -> softplus. Every step is pointwise in the bin
        axis (BatchNorm in eval mode, a kernel-1 convolution), so slicing bins before the head is exact."""
        torch = self._torch
        fin = self._fin
        z = fin.act(fin.norm(e))
        W = fin.conv.weight.index_select(0, tracks_t)
        b = fin.conv.bias.index_select(0, tracks_t)
        return fin.output_act(torch.nn.functional.conv1d(z, W, b))

    # ---------------------------------------------------------------- Triton autotuner garbage (MEMORY)
    def forward(self, x: np.ndarray, replicate: Any) -> np.ndarray:
        a0 = self._allocated()
        out = BB.BorzoiBackend.forward(self, x, replicate)
        self._collect_autotune_garbage(a0)
        return out

    def scalar_gradient(self, x: np.ndarray, replicate: Any, scalar_fn) -> np.ndarray:
        a0 = self._allocated()
        g = BB.BorzoiBackend.scalar_gradient(self, x, replicate, scalar_fn)
        self._collect_autotune_garbage(a0)
        return g

    def _allocated(self) -> int:
        cuda = str(self.device).startswith("cuda")
        return self._torch.cuda.memory_allocated() if cuda else 0

    def _collect_autotune_garbage(self, before: int) -> None:
        """Collect when a call left more than 1 GiB more on the device than it found. The first calls in a process
        run Triton's autotuner over mamba_ssm's kernel configurations; some need more shared memory than a GPU has
        (OutOfResources: up to 263,168 bytes, against 101,376 on an RTX 6000 Ada), and each caught exception's
        traceback holds the call stack's frames, the trunk's activations with them, in a reference cycle: 5.9 GiB of
        dead tensors after one forward, which the next gradient would add to. A call otherwise leaves at most a fold it
        cached (553 MB)."""
        if str(self.device).startswith("cuda") and self._allocated() > before + 2**30:
            import gc
            gc.collect()

    # ---------------------------------------------------------------- provenance
    def provenance(self) -> dict:
        import baskerville
        import mamba_ssm
        import triton
        torch = self._torch
        return {"backend": "cerberus via baskerville SeqNN (calico/baskerville releases/cerberus), "
                           "backend_cerberus.CerberusBackend",
                "baskerville_commit": BASKERVILLE_COMMIT,
                "baskerville_file": os.path.abspath(baskerville.__file__),
                "versions": {"torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__,
                             "mamba_ssm": mamba_ssm.__version__},
                "weights": self._weights_rec[: self.theta["replicates"]],
                "params_json": os.path.join(self.weights, "params.json"),
                "params_json_sha256": self._params_sha256,
                "targets_sha256": TARGETS_SHA256,
                "device": self.device,
                "replicate_cache_device": self._replicate_cache_device,
                "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
                "precision": self._precision,
                "n_bins": self.meta.n_bins,
                "crop_bins": self.meta.crop_bins,
                "narrow_tracks": list(self._narrow),
                "gate_calls": self._gate_checks,
                "gate_worst_value_rel": self._gate_worst_value,
                "gate_worst_deriv_rel": self._gate_worst_deriv,
                "gate_deriv_skipped": self._gate_deriv_skipped,
                "gate_deriv_samples": self.gate_deriv_samples}
