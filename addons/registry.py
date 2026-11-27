"""
registry.py -- the one way an add-on extends score_eg: screens, track sets, models, backends, settings and engine
functions. An add-on is a module in addons/ that makes these calls at import; score.py imports the add-ons, and a script
or test that resolves the same configs imports score.

    R.register_screen("myscreen", "inputs/myscreen.hg38.tsv")       # a pair table, its genes keyed on gene_id
    R.extend_choices("cell_type", "mycells")                        # a new value of an existing setting
    R.register_track_set(S.BORZOI_META, ("rnaseq", "mycells"), (t1, t2), strands={t1: "+", t2: "-"},
                         transform=(0.3, 0.75, 384.0))              # that cell type's tracks on one model
    R.register_model(MY_META, "torch, and the weights it reads", build)            # a new model
    R.register_backend("alphagenome", build)    # another implementation of a model the engine builds
    R.add_param("my_setting", S.Param(("a", "b"), "a"))             # a new setting, which the add-on reads
    inner = R.wrap("readout_bins", my_readout_bins)  # ... by replacing an engine function, calling inner otherwise
    R.on_backend(hook)                          # hook(backend) on every backend built

build(theta, device, fasta) returns the backend of a real run; synthetic runs keep the engine's stand-in, on its own
geometry. score_eg.frame_selftest(score_eg.MODEL_META[name], theta) probes a new model's declared geometry without its
weights; whether that geometry describes the model is scripts/check_backend.py's to check, on the weights.

Every write adds. A key that exists keeps its value when the new one is equal and is refused when it differs, and a
choice already offered is not offered twice, so the add-ons can be imported in any order and give the same settings,
models and tracks (choices are listed in import order). Each add-on runs once per process: reloading one is not
supported.
"""
from __future__ import annotations

import dataclasses

import score_eg as S

#: model -> build(theta, device, fasta): the backend of a real run of that model
BUILDERS = {}
#: hook(backend), called on every backend built, real or synthetic
HOOKS = []
#: the engine's own make_backend, which builds every model without a registered builder
ENGINE_MAKE_BACKEND = S.make_backend


def put(mapping, key, value, where):
    """mapping[key] = value, unless key holds another value: an add-on never changes what is there."""
    if key in mapping and mapping[key] != value:
        raise RuntimeError(f"{where}[{key!r}] is {mapping[key]!r}; an add-on may not change it to {value!r}")
    mapping[key] = value


def extend_choices(name, *values):
    """Offer `values`, in order, among the choices of the setting `name` (score_eg.Param is frozen: replaced)."""
    p = S.PARAMS[name]
    add = tuple(v for v in values if v not in p.choices)
    if add:
        S.PARAMS[name] = dataclasses.replace(p, choices=tuple(p.choices) + add)


def add_param(name, param):
    """A new setting (a score_eg.Param); the add-on that adds it also reads it, by wrapping the engine (wrap)."""
    put(S.PARAMS, name, param, "PARAMS")


def register_screen(name, table, key="gene_id"):
    """A CRISPRi screen: its pair table (relative to the repository, or absolute) and the column its genes are
    keyed on."""
    put(S.SCREEN_TABLES, name, (table, key), "SCREEN_TABLES")
    extend_choices("screen", name)


def register_track_set(meta, key, tracks, strands, transform=None, positional=False):
    """The tracks the readout key = (assay, cell_type) reads on model `meta`.

    strands: each track's strand, '+', '-' or '.' (unstranded: read for genes on both strands); tracks the model
    already strands (Borzoi's CAGE block) may be left out. A model with a strand column needs a strand for every
    track, or the strand mask cannot keep a gene's own strand. positional: the model numbers each set's tracks 0..n-1
    (AlphaGenome), so strands are kept per set. transform: the set's (scale, exponent, clip_soft), which a model that
    un-squashes by set needs."""
    tracks, strands = tuple(tracks), dict(strands)
    bad = {t: s for t, s in strands.items() if s not in ("+", "-", ".", None)}
    if bad:
        raise RuntimeError(f"{meta.name} {key}: a strand is '+', '-' or '.' (unstranded), got {bad}")
    clash = [] if positional else sorted(t for t, s in strands.items()
                                         if s == "." and meta.track_strand.get(t) in ("+", "-"))
    if clash:                   # refused before anything is registered, in the strand the caller wrote
        raise RuntimeError(f"{meta.name} {key}: tracks {clash} are stranded on this model, not '.'")
    strands = {t: None if s == "." else s for t, s in strands.items()}      # the strand mask reads None as unstranded
    known = strands if positional else {**meta.track_strand, **strands}
    if meta.has_strand_column and any(t not in known for t in tracks):
        raise RuntimeError(f"{meta.name} {key}: no strand for tracks {[t for t in tracks if t not in known]}")
    if transform is None and meta.scalar_is_squashed and meta.transform_generation != "none":
        raise RuntimeError(f"{meta.name} {key}: un-squashing needs the set's (scale, exponent, clip_soft)")
    where = f"MODEL_META[{meta.name!r}]"
    put(meta.tracks, key, tracks, where + ".tracks")
    if positional:
        put(meta.track_strand_by_set, key, strands, where + ".track_strand_by_set")
    else:
        for t, s in strands.items():
            put(meta.track_strand, t, s, where + ".track_strand")
    if transform is not None:
        put(meta.transform_constants, key, tuple(transform), where + ".transform_constants")


def register_model(meta, requirements, build, replicates=()):
    """A model the engine does not build: its ModelMeta, what a real run needs (quoted when its packages are missing
    and the repository has no requirements-<model>.txt for it), extra replicate counts, and build(theta, device, fasta)
    for real runs; synthetic runs keep the engine's stand-in, on its own geometry."""
    put(S.MODEL_META, meta.name, meta, "MODEL_META")
    extend_choices("model", meta.name)
    extend_choices("replicates", *replicates)
    put(S.BACKEND_REQUIREMENTS, meta.name, requirements, "BACKEND_REQUIREMENTS")
    register_backend(meta.name, build)


def register_backend(model, build):
    """Real runs of `model` get build(theta, device, fasta) instead of the engine's backend."""
    put(BUILDERS, model, build, "registry.BUILDERS")


def on_backend(hook):
    """Call hook(backend) on every backend built from now on."""
    if hook not in HOOKS:
        HOOKS.append(hook)


def wrap(name, fn):
    """Make fn score_eg.<name> and return the function it replaces, which fn calls for everything it leaves as is."""
    inner = getattr(S, name)
    setattr(S, name, fn)
    return inner


def make_backend(theta, which, device="cuda", fasta=None):
    """score_eg.make_backend, dispatching real runs of a registered model to its builder."""
    build = BUILDERS.get(theta["model"]) if which != "synthetic" else None
    backend = (build(theta, device=device, fasta=fasta) if build else
               ENGINE_MAKE_BACKEND(theta, which, device=device, fasta=fasta))
    for hook in HOOKS:
        hook(backend)
    return backend


S.make_backend = make_backend
