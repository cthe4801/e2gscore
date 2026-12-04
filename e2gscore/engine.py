"""The scoring engine (score_eg.py and its add-ons) as one function: `run(job)` takes a job and returns its scores.

A job is a dictionary of plain values, so it can run here or in a model's own Python environment (environments.py):

    model      the model's name in the engine: enformer, borzoi, flashzoi, cerberus, ntv3, alphagenome
    config     the settings file the run starts from, relative to the engine's folder
    changes    settings that differ from that file
    weights    the trained copies to load: folders, or Cerberus's fold numbers (weights.py); None: the engine's own
    settings   settings that the person changed (docs/parameters.md lists all of them)
    tracks     the tracks to read: {"assay": "rnaseq", "index": [...], "strand": ["+", "-", ...], "transform": ...}
    genes      the genes, as genes.Gene tuples
    elements   for each gene, [[start, end], ...] to score, or None: score tiles along the whole window
    tile       [width, step] of those tiles in bp
    fasta      a genome, or None: hg38, fetched as needed (genome.py)
    device     "cuda", "cpu", or None: the GPU where there is one

The engine itself is imported only here, and only when a job runs.
"""
from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib.machinery
import json
import math
import os
import sys
from functools import lru_cache, partial, partialmethod

HERE = os.path.dirname(os.path.abspath(__file__))


def folder() -> str:
    """The folder of score_eg.py: inside the installed package, or the repository's root in a source checkout."""
    inside = os.path.join(HERE, "_engine")
    return inside if os.path.exists(os.path.join(inside, "score_eg.py")) else os.path.dirname(HERE)


#: the engine's modules, while a person's own are in place
_modules: dict = {}
_working = False


@contextlib.contextmanager
def inside():
    """The engine's files have everyday names, such as registry.py. They go by them only while it works, so that a person's own files keep
    theirs before and after."""
    global _working
    if _working:
        yield
        return
    places = [os.path.join(folder(), "addons"), folder()]
    names = {f[:-3] for p in places for f in os.listdir(p) if f.endswith(".py")}
    theirs = {n: sys.modules.pop(n) for n in names & set(sys.modules)}
    sys.modules.update(_modules)
    sys.path[:0] = places
    _working = True
    try:
        yield
    finally:
        _working = False
        _modules.update({n: sys.modules.pop(n) for n in names & set(sys.modules)})
        sys.modules.update(theirs)
        for place in places:
            sys.path.remove(place)


@lru_cache(maxsize=None)
def load():
    """(score_eg, registry), with every model of the repository registered."""
    with inside():
        import registry
        import score_eg
        _remembered.append(score_eg._reference_seq)
        import astrocytes, tss_rules, cerberus_register, flashzoi_register, ntv3_register, readout_tss_set  # noqa: E401,F401
        import backend_alphagenome_lean, ism_fast, ism_fast_cerberus, ism_fast_ntv3  # noqa: E401,F401
        backend_alphagenome_lean.install()          # AlphaGenome's gradients on a GPU with less than 40 GB
        ism_fast.install()                          # in silico mutagenesis that recomputes only what an edit changes
        registry.extend_choices("replicates", *range(2, 9))                     # any number of a model's copies
        _keep_gradients(score_eg, registry)
        return score_eg, registry


#: the gradients of the last genes, so that the next question about one of them needs no model: {all that they depend on: the gradients}
_kept: dict = {}
MEMORY = 1 << 28                            # bytes of them
#: the settings that only act on finished gradients
AFTERWARDS = ("abs_map", "enh_agg", "enh_span", "gaussian_sigma", "gaussian_truncate", "normalise")


#: the predicted expression of the genes in hand, one number for each trained copy of the model
_expression: dict = {}


def _keep_gradients(S, R):
    def attribution_map(window, gene, copy, augmented, theta, resolved, backend):
        ask = (window, gene, copy, augmented, theta, resolved, backend)
        if not any(backend is b for b in _loaded.values()):         # a person's own model, which may have changed since
            gradients = inner(*ask)
            _expression.setdefault(gene.gid, []).append(getattr(backend, "_last_T", math.nan))
            return gradients
        key = repr((window, gene, copy, augmented, S._REFERENCE["path"], sorted((k, v) for k, v in theta.items() if k not in AFTERWARDS)))
        found = _kept.pop(key, None)
        if found is None:
            gradients = inner(*ask)
            found = gradients, {k: getattr(backend, k) for k in ("_last_T", "_last_u") if hasattr(backend, k)}
        _kept[key] = found                                          # the last one used is the last to go
        while len(_kept) > 1 and sum(g.nbytes for g, _ in _kept.values()) > MEMORY:
            del _kept[next(iter(_kept))]
        for name, value in found[1].items():                        # the gene's predicted signal, which the engine reads after a gradient
            setattr(backend, name, value)
        _expression.setdefault(gene.gid, []).append(found[1].get("_last_T", math.nan))
        return found[0].copy()

    def ism_map(gene, enhancers, window, copy, augmented, theta, resolved, backend):
        answer = inner_ism(gene, enhancers, window, copy, augmented, theta, resolved, backend)
        signal = answer[1]
        if theta["log_scalar"]:                                     # one logarithm for each track, or for all of them
            import numpy as np
            signal = float(np.mean((2.0 if backend.meta.log_base == "2" else math.e) ** np.asarray(signal)))
        _expression.setdefault(gene.gid, []).append(signal)
        return answer

    inner, inner_ism = R.wrap("attribution_map", attribution_map), R.wrap("ism_map", ism_map)


#: the engine's function that reads DNA, which keeps what it read, by position only
_remembered: list = []


def _register_tracks(S, R, model, tracks):
    """Offer these tracks to the engine as a `cell_type` of their own, and return its name."""
    name = "tracks-" + hashlib.sha1(json.dumps(tracks, sort_keys=True).encode()).hexdigest()[:12]
    meta, key, index, strand = S.MODEL_META[model], (tracks["assay"], name), tracks["index"], tracks["strand"]
    R.extend_choices("cell_type", name)
    if model == "alphagenome":                  # numbers each set's tracks from 0
        import backend_alphagenome
        R.put(backend_alphagenome.ABSOLUTE_TRACKS, key, tuple(index), "ABSOLUTE_TRACKS")
        R.register_track_set(meta, key, range(len(index)), dict(enumerate(strand)), positional=True)
    elif model == "ntv3":                       # reads tracks by sample name, every _P track before every _M
        import backend_ntv3
        samples, reads = tuple(dict.fromkeys(i[:-2] for i in index)), dict(zip(index, strand))
        R.put(backend_ntv3.TRACK_SAMPLES, key, samples, "TRACK_SAMPLES")
        order = [s + end for end in ("_P", "_M") for s in samples]
        R.register_track_set(meta, key, range(len(order)), {i: reads[t] for i, t in enumerate(order)}, positional=True)
    else:
        strands = dict(zip(index, strand)) if meta.has_strand_column else {}
        transform = tracks.get("transform")
        R.register_track_set(meta, key, index, strands, transform=tuple(transform) if transform else None)
    return name


def settings(S, job, cell_type):
    """The engine's settings for a job: its file, with the job's own values on top."""
    import yaml
    with open(os.path.join(folder(), job["config"]), encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    unknown = sorted(set(job["settings"]) - set(S.PARAMS))
    if unknown:
        raise ValueError(f"unknown setting {', '.join(unknown)}; docs/parameters.md lists them")
    own = dict(job.get("changes", {}), **job["settings"])
    for name, value in own.items():                     # the engine offers the numbers that the papers used; a person may try any other
        if isinstance(value, (int, float)) and not isinstance(value, bool) and S.PARAMS[name].choices:
            load()[1].extend_choices(name, value)
    raw.update(own, model=job["model"], assay=job["tracks"]["assay"], cell_type=cell_type)
    theta = S.fill_defaults(raw)
    S.validate(theta)
    return theta


def tiles(start, end, width, step):
    """Places of this width, whose middles are the middles of the steps: those of a profile are the same as those of the sliding search."""
    return [[a, a + width] for a in range(start + step // 2 - width // 2, end - width + 1, step) if a >= start]


def run(job, backend=None):
    with inside():
        return _run(job, backend)


def _run(job, backend):
    """For each gene: {"gene", "window": [start, end], "readable", "elements": [[start, end], ...], "score", "reached"}. An element
    outside the model's window has no score (reached is False), and a gene that the model cannot read there has none at all."""
    S, R = load()
    if backend is None:
        cell_type = _register_tracks(S, R, job["model"], job["tracks"])
    else:
        cell_type = job["tracks"]["name"]
    theta = settings(S, job, cell_type)
    fasta = job.get("fasta") or _fetched_genome(S, R)
    if S._REFERENCE["path"] != fasta:           # another genome than in the last call
        _remembered[0].cache_clear()
    S.set_reference(fasta)
    if backend is None:
        backend = _backend(S, theta, _device(job.get("device")), fasta, job.get("weights"))
    S.check_backend(theta, backend)
    rho, out, places, pairs, bins = S.resolve(theta, backend.meta), [], {}, [], {}
    for g, elements in zip(job["genes"], job["elements"]):
        gene_id, _, chrom, strand, tss, _, starts, exons = g
        gene = S.Gene(gid=gene_id, chrom=chrom, strand=strand, provided_tss=tss, gencode_tss=tuple(starts),
                      exons=tuple(tuple(e) for e in exons), gencode="v50")
        window = S.anchor_windows(None, gene, theta, rho, backend)[0]
        if elements is None:
            elements = tiles(max(0, window.start), window.start + window.length, *job["tile"])
        readable = _readable(S, gene, window, theta, backend.meta)
        bins[gene_id] = len(S.readout_bins(gene, window, theta, backend.meta)) if readable else 0
        result = {"gene": gene_id, "window": [window.start, window.start + window.length], "elements": elements, "readable": readable,
                  "score": [None] * len(elements), "reached": [False] * len(elements)}
        out.append(result)
        for i, (a, b) in enumerate(elements if readable else ()):
            # an enhancer's name is its place, as in the papers: the engine seeds its shuffles with it
            key = gene_id, f"{chrom}:{a}-{b}"
            if key not in places:
                pairs.append((S.Enhancer(chrom, a, b, key[1]), gene))
            places.setdefault(key, []).append((result, i))
    _expression.clear()
    rows = S.run_experiment(pairs, theta, backend)[0] if pairs else []
    for result in out:
        found = [x for x in _expression.get(result["gene"], []) if math.isfinite(x)]
        # the average over where the gene is read: its exons, or its transcription start
        result["expression"] = sum(found) / len(found) / bins[result["gene"]] if found else None
    # mutagenesis gives a log2 change for every model, as in the papers' tables; the engine takes some models' logarithms to base e
    unit = math.log(2) if theta["method"] == "ism" and theta["log_scalar"] and backend.meta.log_base == "e" else 1.0
    for r in rows:
        if r["in_window"]:
            for result, i in places[r["gene"], r["enhancer"]]:
                result["score"][i], result["reached"][i] = float(r["score"]) / unit, True
    return out


def _readable(S, gene, window, theta, meta):
    """Whether the model predicts anything where the gene is read. For a gene with no start site in what it predicts, the engine would read
    the middle of the gene instead of a promoter; here it has no score, as in the papers."""
    if theta["region"] == "all-tss":
        import readout_tss_set
        return bool(readout_tss_set._union(gene, window, theta, meta, gene.gencode_tss))
    return bool(S.readout_bins(gene, window, theta, meta))


#: the last model loaded, kept for the next call: {what it was built for: the model}
_loaded = {}


def _backend(S, theta, device, fasta, weights):
    # Enformer's adapter reads any track; the others are built for the readout
    key = repr((theta["model"], device, fasta, weights, theta["model"] == "enformer" or sorted(S.gpu_subset(theta).items())))
    if key not in _loaded:
        _kept.clear()
        if _loaded:                     # two models rarely fit on one GPU
            _loaded.clear()
            gc.collect()
            if "torch" in sys.modules:
                sys.modules["torch"].cuda.empty_cache()
        if device == "cpu":
            from .catalog import MODELS
            n = max(1, round(MODELS[theta["model"]].minutes[1] * 8 / min(8, os.cpu_count() or 8)))          # the catalog's are for 8 cores
            longer = ", and longer for mutagenesis" if theta["method"] == "ism" else ""
            _announce(f"{_processor()}: about {n} minute{'s'[:n != 1]} a gene{longer}, and up to 12 GB of memory")
            os.environ.setdefault("SCORE_EG_AG_GRAD", "lean")           # AlphaGenome 1's gradients in 7 GB instead of 44
        else:
            _announce(_gpu(device))
        with contextlib.suppress(ImportError):
            from . import oldtorch
            oldtorch.install()
        if theta["model"] == "cerberus":
            from . import cerberus
            cerberus.install()
        for name in ("transformers", "transformers.utils"):     # NTv3's adapter makes stand-ins for these that it cannot find again
            if getattr(sys.modules.get(name), "__spec__", True) is None:
                sys.modules[name].__spec__ = importlib.machinery.ModuleSpec(name, None)
        with _copies(theta["model"], weights):
            _loaded[key] = S.make_backend(theta, "real", device=device, fasta=fasta)
        if theta["model"] in _TAKES and hasattr(_loaded[key], "model"):
            from .pieces import borzoi
            _loaded[key].model.checkpointed_embs = partial(borzoi, _loaded[key].model)
    return _loaded[key]


#: the adapters that take a list of trained copies: (module, class)
_TAKES = {"borzoi": ("backend_borzoi", "BorzoiBackend"), "flashzoi": ("backend_flashzoi", "FlashzoiBackend")}


@contextlib.contextmanager
def _copies(model, weights):
    """Let the engine build a model from these copies."""
    if weights and model in _TAKES:
        module, name = _TAKES[model]
        adapter, what = getattr(importlib.import_module(module), name), "__init__"
        new = partialmethod(adapter.__init__, checkpoints=tuple(weights))
    elif weights and model == "cerberus":       # it asks for folds 0, 1, ...: give it the chosen ones, in order
        from backend_cerberus import CerberusBackend as adapter
        what, check = "_check_file", adapter._check_file
        new = lambda self, fold: check(self, weights[fold])         # noqa: E731
    else:                                       # the others find theirs by an environment variable
        yield
        return
    old = getattr(adapter, what)
    setattr(adapter, what, new)
    try:
        yield
    finally:
        setattr(adapter, what, old)


@lru_cache(maxsize=None)
def _announce(line):
    """Say where the model runs, once."""
    print(line, file=sys.stderr)


def _processor():
    """Why the processor does it."""
    with contextlib.suppress(ImportError):
        import torch
        if torch.cuda.is_available():
            return "Using the processor"
    return "No NVIDIA GPU was found, so the processor does this"


def _gpu(device):
    """Which GPU it is."""
    import torch
    return f"Using the GPU: {torch.cuda.get_device_name(torch.device(device))}"


@lru_cache(maxsize=None)
def _use_freest_gpu():
    """Of several GPUs, the one with the most free memory: once, because the model stays there."""
    import torch
    count = torch.cuda.device_count()
    if count > 1:
        torch.cuda.set_device(max(range(count), key=lambda i: torch.cuda.mem_get_info(i)[0]))


def _device(device):
    if device:
        return device
    import torch
    if not torch.cuda.is_available():
        return "cpu"
    _use_freest_gpu()
    if os.name == "nt":                         # else a full GPU goes on in the computer's own memory there, which takes hours
        free, total = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(free / total)
    return "cuda"


@lru_cache(maxsize=None)
def _fetched_genome(S, R):
    """The FASTA of genome.py, which gets every window of DNA just before the engine reads it."""
    from . import genome

    def reference_seq(chrom, start, length):
        if S._REFERENCE["path"] != path:
            return inner(chrom, start, length)
        genome.fetch(chrom, start, start + length)
        dna = inner(chrom, start, length)
        if "\0" in dna:                     # a network disk can show another computer's download late
            raise RuntimeError(f"{path} does not show {chrom}:{start}-{start + length} yet. Try again in a minute")
        return dna

    path, inner = genome.fasta(), R.wrap("_reference_seq", reference_seq)
    return path
