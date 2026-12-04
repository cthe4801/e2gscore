"""Cell types and tissues by name, and the tracks of each model that measure them.

data/cell_types.tsv lists every sample in the order a biologist looks for it: organ system, organ, then the tissue, its
parts, its cells, and the cell lines that came from it. data/tracks/<model>.tsv lists a model's expression tracks and the
sample each one measures. docs/package.md describes both tables and how to add to them.
"""
from __future__ import annotations

import csv
import difflib
import json
import os
import re
from functools import lru_cache
from typing import Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
#: how people write a readout, in small letters and without punctuation -> its name in the tables
READOUTS = {"rna": "rnaseq", "rnaseq": "rnaseq", "rnaseqexons": "rnaseq", "cage": "cage", "cagetss": "cage", "procap": "procap",
            "cageeverytss": "cage-every-tss", "cageateverytss": "cage-every-tss", "singlecell": "single-cell",
            "scrna": "single-cell", "scrnaseq": "single-cell", "singlecellrnaseq": "single-cell"}
#: ... and the name shown to people
READOUT_NAMES = {"rnaseq": "RNA-seq", "cage": "CAGE", "cage-every-tss": "CAGE at every TSS", "procap": "PRO-cap",
                 "single-cell": "single-cell RNA-seq"}
STAGES = {"fetal": "fetal", "foetal": "fetal", "embryonic": "fetal", "adult": "postnatal", "postnatal": "postnatal"}


class CellType(NamedTuple):
    system: str
    organ: str
    id: str                     # UBERON (tissue), CL (cell type), or EFO, CLO, Cellosaurus (cell line)
    name: str                   # its official name
    everyday_names: str         # names that mean this sample only
    search_words: str           # words that find it, which other samples may share
    kind: str                   # tissue, primary cell, differentiated in vitro, or cell line
    includes: str               # a general type (astrocyte): the types it stands for where a model lacks its own track


class Choice(NamedTuple):
    """What a name stands for in one model."""
    name: str                   # its official name: "Ammon's horn", "fetal liver"
    readout: str
    tracks: List[Dict[str, str]]
    asked: Optional[str] = None             # the name the person gave: "hippocampus"


@lru_cache(maxsize=None)
def table() -> List[CellType]:
    with open(os.path.join(DATA, "cell_types.tsv"), encoding="utf-8") as fh:
        return [CellType(**row) for row in csv.DictReader(fh, delimiter="\t")]


@lru_cache(maxsize=None)
def model_tracks(model: str) -> List[Dict[str, str]]:
    """Every expression track of a model, as rows of its table. Flashzoi predicts Borzoi's tracks."""
    if model == "ntv3":
        return _ntv3_tracks()
    with open(os.path.join(DATA, "tracks", f"{'borzoi' if model == 'flashzoi' else model}.tsv"), encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _ntv3_tracks() -> List[Dict[str, str]]:
    """NTv3 was trained on Borzoi's datasets and names its tracks after them. The list is under NTv3's licence, so it is
    read from the person's own copy of the model ($NTV3_WEIGHTS); without one, nothing is listed."""
    from .environments import ntv3_metadata
    path = ntv3_metadata()
    if not path:
        return []
    with open(path, encoding="utf-8") as fh:
        names = json.load(fh)["bigwigs_per_file_assembly"]["hg38"]
    pairs: Dict[str, List[dict]] = {}
    for r in model_tracks("borzoi"):
        if r["strand"] != ".":
            pairs.setdefault(r["source"], []).append(r)             # a dataset's _P track comes first, then its _M
    return [dict(pairs[n[:-2]][n.endswith("_M")], track=n, scale="1") for n in names
            if n.endswith(("_P", "_M")) and n[:-2] in pairs]


def _singular(text: str) -> str:
    return re.sub(r"(?<=[a-z]{3})s\b", "", text.lower())


def _plain(text: str) -> str:
    """A name in small letters, singular and without punctuation, for comparing: 'CD8+ T cells' -> 'cd8+tcell'."""
    return re.sub(r"[^a-z0-9+]", "", _singular(text))


def _loose(text: str) -> str:
    """... and without what people write in different ways: British spelling, '+', and a last word 'cell' or 'line'.
    'CD34+ cells' and 'CD34' are the same, and so are 'bronchial epithelium' and 'bronchial epithelial cell'."""
    text = re.sub(r"( cell)?( line)?$", "", _singular(text).replace("epithelium", "epithelial"))
    return _plain(text).replace("+", "").replace("ae", "e").replace("oe", "e")


def _parts(text: str) -> List[str]:
    return [t for t in text.split("; ") if t]


@lru_cache(maxsize=None)
def _named() -> List[Tuple[Callable[[str], str], Dict[str, List[CellType]]]]:
    """Ways to find samples by name, the strictest first: (how to compare, {name: samples}). Official names and IDs come
    before everyday names, and those before search words."""
    out = []
    for same in (_plain, _loose):
        for words in (lambda c: [c.id, c.name], lambda c: _parts(c.everyday_names), lambda c: _parts(c.search_words)):
            names: Dict[str, List[CellType]] = {}
            for c in table():
                for key in dict.fromkeys(map(same, words(c))):
                    names.setdefault(key, []).append(c)
            out.append((same, names))
    return out


def _meanings(text: str):
    """(samples, stage) for each way to read a name, the most exact first: 'fetal liver' is the fetal tracks of liver."""
    first, _, rest = text.strip().partition(" ")
    stage, known = STAGES.get(first.lower()) if rest else None, False
    for same, names in _named():
        if same is _loose and known:            # 'bone marrow' is not 'bone marrow cell'
            return
        for name, s in ((text, None), (rest, stage)) if stage else ((text, None),):
            if same(name) in names:
                known = True
                yield names[same(name)], s


def assay(readout: str) -> str:
    """The kind of track that a readout reads."""
    return "cage" if readout == "cage-every-tss" else readout


def find(model: str, cell_type: str, readouts: Sequence[str]) -> Choice:
    """The tracks of `model` that measure `cell_type`, in the first of the readouts that has any. A name that is unknown,
    or could be several samples, is an error that says what there is."""
    for readout in readouts:
        rows = [r for r in model_tracks(model) if r["assay"] == assay(readout)]
        for samples, stage in _meanings(cell_type):
            found = [Choice(_shown(c, tracks), readout, tracks) for c in samples
                     for tracks in [_tracks_of(c, stage, rows)] if tracks]
            if len(found) == 1:
                return found[0]
            if found:
                raise ValueError(f"{cell_type!r} could be {join(f.name for f in found)}. Use one of these names")
        named = [r for r in rows if _plain(r["sample"]) == _plain(cell_type)]       # the sample's own name in the model
        if named:
            return Choice(cell_type, readout, named)
    raise ValueError(_explain(model, cell_type, readouts[0]))


def pick(model: str, wanted: Iterable, readouts: Sequence[str]) -> Choice:
    """Tracks picked by hand, of the first of these readouts that has them all: AlphaGenome numbers each readout from 0. A gene reads
    the track of its own strand, so each track's other strand comes with it."""
    wanted, kinds = {str(t) for t in wanted}, {assay(r) for r in readouts}
    every = [r for r in model_tracks(model) if r["assay"] in kinds]
    for readout in readouts:
        rows = [r for r in every if r["assay"] == assay(readout)]
        picked = [r for r in rows if r["track"] in wanted]
        if {r["track"] for r in picked} == wanted:
            break
    else:
        unknown = sorted(wanted - {r["track"] for r in every})
        raise ValueError(f"{model} has no expression track {', '.join(unknown)}. e2g.tracks({model!r}) lists them" if unknown else
                         "these tracks belong to different readouts; score them in separate calls")
    if len({r["scale"] for r in picked}) > 1:
        raise ValueError("these tracks are on different scales, so they cannot be averaged; score them in separate calls: "
                         + "; ".join(dict.fromkeys(f"{r['sample']} (scale {r['scale']})" for r in picked)))
    if model == "alphagenome2" and len(wanted) > 1:
        raise ValueError("AlphaGenome 2 reads one sample at a time; score each in a call of its own")
    pairs = {(r["source"], r["sample"], r["assay"], r["scale"]) for r in picked if r["strand"] != "."}
    both = [r for r in rows if r["track"] in wanted and r["strand"] == "."
            or r["strand"] != "." and (r["source"], r["sample"], r["assay"], r["scale"]) in pairs]
    return Choice("; ".join(dict.fromkeys(r["sample"] for r in picked)), readout, both)


def _tracks_of(c, stage, rows):
    """A sample's tracks in one life stage: `stage`, or else after birth where there are any, or else fetal. A general
    type with none of its own in that stage (astrocyte) has those of the types it includes."""
    used = [r for r in rows if r["used"] == "1"]
    for fetal in {"fetal": [True], "postnatal": [False]}.get(stage, [False, True]):
        for ids in ([c.id], _parts(c.includes)):
            tracks = [r for r in used if r["cell_type"] in ids and (r["stage"] == "fetal") == fetal]
            if tracks:
                return tracks
    return []


def _shown(c, tracks):
    """Its official name, with "fetal" where the tracks are and the name does not say so."""
    fetal = tracks[0]["stage"] == "fetal" and c.system != "Placenta and umbilical cord" and "embryonic" not in c.name
    return f"fetal {c.name}" if fetal else c.name


def _explain(model, cell_type, readout):
    """Why a name gave no track, and what to use instead."""
    readout = assay(readout)
    rows = [r for r in model_tracks(model) if r["assay"] == readout]
    samples = next((s for s, _ in _meanings(cell_type)), [])
    ids, has = {c.id for c in samples}, {r["cell_type"] for r in rows if r["used"] == "1"}
    if samples:
        text = f"{model} has no {READOUT_NAMES[readout]} track for {cell_type!r}"
        why = [r["note"] for r in rows if r["cell_type"] in ids and r["note"]]
        if why:
            text += f" that can be relied on ({why[0]}). To read it anyway, pass tracks= from e2g.tracks()"
        other = sorted({READOUT_NAMES[r["assay"]] for r in model_tracks(model) if r["cell_type"] in ids
                        and r["used"] == "1"})
        text += f". It has {join(other)}: pass readout={other[0]!r}" if other else ""
        near = [c.name for c in table() if c.id in has and c.organ == samples[0].organ][:8]
    else:
        text = f"no cell type or tissue is called {cell_type!r}"
        spelt = {_plain(n): c.name for c in table() if c.id in has for n in (c.name, *_parts(c.everyday_names))}
        close = [spelt[k] for k in difflib.get_close_matches(_plain(cell_type), spelt, n=3, cutoff=0.8)]
        if close:
            return f"{text}. Did you mean {join(dict.fromkeys(close))}? e2g.cell_types() lists them all"
        words = [w[:6] for w in re.split(r"[^a-z0-9+]+", cell_type.lower()) if len(w) > 2]
        match = {c: sum(w in " ".join((c.name, c.everyday_names, c.search_words)).lower() for w in words)
                 for c in table() if c.id in has}
        near = [c.name for c, n in match.items() if n and n == max(match.values())][:12]
    return text + (f". {model} has {join(near, 'and')}" if near else "") + ". e2g.cell_types() lists them all"


def join(items, word="or") -> str:
    items = [str(i) for i in items]
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])}{',' if len(items) > 2 else ''} {word} {items[-1]}"


def readout_name(readout: str) -> str:
    """'RNA-seq', 'rna' -> 'rnaseq'"""
    key = re.sub(r"[^a-z]", "", readout.lower())
    if key not in READOUTS:
        raise ValueError(f"readout={readout!r} is not one of {join(READOUT_NAMES.values())}")
    return READOUTS[key]


def cell_types(search: Optional[str] = None, model: Optional[str] = None):
    """The cell types and tissues you can name, in the order of the body's organs, and the readouts each model has of
    them. cell_types("liver") shows the matching ones; cell_types(model="borzoi") those that one model has."""
    import pandas as pd

    from .catalog import MODELS, find as find_model
    text = {c: " ".join(c[:6]).lower() for c in table()}
    words = [re.escape(w) for w in re.sub(r"s\b", "", (search or "").lower()).split()]
    rows = [c for c in text if re.search(r"\b" + "[ -]".join(words), text[c])] or [c for c in text if all(re.search(w, text[c]) for w in words)]
    d = pd.DataFrame(rows, columns=CellType._fields).drop(columns=["search_words", "includes"])
    model = model and find_model(model).name
    for m in [model] if model else [k for k in MODELS if model_tracks(k)]:
        have = {a: {r["cell_type"] for r in model_tracks(m) if r["assay"] == a and r["used"] == "1"}
                for a in READOUT_NAMES}
        d[m] = [", ".join(READOUT_NAMES[a] for a in have if i in have[a]) for i in d["id"]]
    return d[d[model] != ""].reset_index(drop=True) if model else d


def tracks(model: str, cell_type: Optional[str] = None):
    """A model's own expression tracks: all of them, or those of one cell type. `used` marks the ones that
    score(cell_type=...) reads, and `note` says why another is left out. To choose your own, pass their numbers from the
    `track` column: score(tracks=[...])."""
    import pandas as pd

    from .catalog import find as find_model
    model = find_model(model).name
    rows = model_tracks(model)
    if cell_type:
        meant = [({c.id for c in samples}, stage) for samples, stage in _meanings(cell_type)][:1]
        rows = [r for r in rows if any(r["cell_type"] in ids and stage in (None, r["stage"]) for ids, stage in meant)
                or _plain(r["sample"]) == _plain(cell_type)]
        if not rows:
            raise ValueError(f"{model} has no track for {cell_type!r}. e2g.cell_types() lists what it has")
    d = pd.DataFrame(rows)
    return d.assign(used=d["used"] == "1")
