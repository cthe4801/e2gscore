"""The models E2GScore can run, and what each one needs.

score() needs five things from a model: its `title`, its `cutoffs`, `choose()` (a cell type's name -> tracks), `job()`
(what to run) and `run()` (jobs -> scores). Model is a model that ships with E2GScore; custom.CustomModel is a person's own.

To add a model: register it with the engine (docs/extending.md), add it to MODELS here, to environments.SETUPS and to
weights.FILES, and put its tracks in data/tracks/. docs/package.md has the steps.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional, Tuple

from . import celltypes, weights

#: method: (the engine's settings file, the readout's name in it, settings that differ from the file). These are the settings
#: of the E2GScore preprint; they are the same for every model.
CONFIGS = {"gradient": ("configs/preprint/green-t1-{}-{}.yaml", {"exons": "rna", "tss": "cage-mane", "every-tss": "gm-alltss-all"}, {}),
           "ism": ("configs/preprint/green-ism-{}-{}.yaml", {"exons": "gm-rna", "tss": "st-cage-mane", "every-tss": "gm-alltss-all"},
                   {"log_scalar": True, "ism_statistic": "abs_diff", "strand_mask": "auto"})}
#: where a gene's expression is read: over its exons, at its main transcription start, or at all of them. The model looks at the DNA around
#: the main start for the second, and around the middle of the gene for the others.
READ_AT = {"rnaseq": "exons", "single-cell": "exons", "cage": "tss", "procap": "tss", "cage-every-tss": "every-tss"}


def config(code: str, readout: str, method: str = "gradient") -> dict:
    """The part of a job that says how to score (engine.py): the settings file, and what differs from it."""
    if method not in CONFIGS:
        raise ValueError(f"method={method!r} is not one of {celltypes.join(CONFIGS)}")
    path, name, changes = CONFIGS[method]
    return {"config": path.format(code, name[READ_AT[readout]]), "changes": changes}


class Readout(NamedTuple):
    """How well a model does with one kind of data, on the pairs of enhancer and gene that CRISPRi tested. None: not worked out yet."""
    cutoff: Optional[float] = None      # the score that finds 70% of the enhancers validated in K562 cells
    k562: Optional[float] = None        # auPRC, the area under the precision-recall curve, in K562 cells
    astrocytes: Optional[float] = None  # ... and in astrocytes


@dataclass(frozen=True)
class Model:
    name: str                           # what people pass: model="borzoi"
    title: str
    code: str                           # its short name in the engine's settings files
    window: int                         # the DNA it reads, in bp
    readouts: Dict[str, Readout]        # what it predicts, the best one first
    minutes: Tuple[float, float]        # what a gene takes with a small GPU (8 GB), and with none (8 processor cores)
    licence: str
    needs: str = ""
    squash: Dict[str, Tuple[float, Optional[float]]] = field(default_factory=dict)      # how its tracks were squashed

    @property
    def cutoffs(self) -> Dict[str, float]:
        return {name: r.cutoff for name, r in self.readouts.items() if r.cutoff}

    def choose(self, cell_type, readout, tracks) -> List[celltypes.Choice]:
        """The tracks to read for each cell type named, or the tracks picked by hand."""
        readouts = [celltypes.readout_name(readout)] if readout else list(self.readouts)
        if tracks is not None:
            return [celltypes.pick(self.name, tracks if isinstance(tracks, (list, tuple, set)) or hasattr(tracks, "tolist") and tracks.ndim else [tracks], readouts)]
        if cell_type is None:
            raise ValueError("which cell type? Pass cell_type='liver', for example; e2g.cell_types() lists them")
        if self.name == "ntv3" and not celltypes.model_tracks("ntv3"):      # its list of tracks comes with its weights
            from . import environments
            environments.prepare(self, weights.default(self.name))
            celltypes.model_tracks.cache_clear()
        return [celltypes.find(self.name, c, readouts)._replace(asked=c)
                for c in ([cell_type] if isinstance(cell_type, str) else cell_type)]

    def job(self, choice: celltypes.Choice, method: str, copies=None) -> dict:
        """What the engine needs to know about the model and the tracks (engine.py). `copies`: score()'s weights."""
        assay, how = celltypes.assay(choice.readout), config(self.code, choice.readout, method)
        squash = self.squash.get(assay)
        if copies is not None:
            copies = weights.choose(self.name, self.title, copies)
            how["changes"] = dict(how["changes"], replicates=len(copies))
        return {"model": self.name, **how, "copies": copies or weights.default(self.name), "tracks": {
            "assay": assay,
            "index": [int(t["track"]) if t["track"].isdigit() else t["track"] for t in choice.tracks],
            "strand": [t["strand"] for t in choice.tracks],
            "transform": [float(choice.tracks[0]["scale"]), *squash] if squash else None}}

    def run(self, jobs: List[dict]) -> List[list]:
        from . import environments
        return environments.run(self, jobs)


MODELS = {m.name: m for m in (
    Model("alphagenome2", "AlphaGenome 2", "ag", 1_048_576,
          {"rnaseq": Readout(0.002226, 0.80, 0.68), "single-cell": Readout(0.001854, 0.79, 0.67)}, (0.2, 0.2),
          "non-commercial (AlphaGenome terms)", "a free API key; it runs on DeepMind's servers"),
    Model("alphagenome", "AlphaGenome 1", "ag", 1_048_576,
          {"rnaseq": Readout(0.00218, 0.78, 0.63), "cage": Readout(0.001318, 0.78, 0.62), "cage-every-tss": Readout(0.001249, 0.78, 0.63),
           "procap": Readout(0.000912, 0.77)}, (0.8, 8),
          "non-commercial (AlphaGenome terms)"),
    Model("cerberus", "Cerberus", "cbr", 786_432,
          {"rnaseq": Readout(0.0007034, 0.72, 0.57), "cage": Readout(0.0003596, 0.67, 0.59), "cage-every-tss": Readout(0.0003762, 0.69, 0.57)}, (1.3, 15),
          "Apache 2.0", squash={"rnaseq": (0.5, None), "cage": (0.5, None)}),
    Model("flashzoi", "Flashzoi", "flz", 524_288,
          {"rnaseq": Readout(0.0009024, 0.72, 0.54), "cage": Readout(0.0002599, 0.68, 0.51), "cage-every-tss": Readout(0.0003485, 0.69, 0.52)}, (0.4, 3),
          "MIT", squash={"rnaseq": (0.75, 384.0), "cage": (1.0, 384.0)}),
    Model("ntv3", "NTv3", "ntv3", 1_048_576,
          {"cage": Readout(0.0005395, 0.66, 0.54), "cage-every-tss": Readout(0.0005031, 0.66, 0.53), "rnaseq": Readout(0.0003161, 0.60, 0.51)}, (1.3, 10),
          "non-commercial (InstaDeep terms)", "a free Hugging Face account"),
    Model("borzoi", "Borzoi", "brz", 524_288,
          {"rnaseq": Readout(0.0008513, 0.67, 0.45), "cage": Readout(0.0002704, 0.60, 0.46), "cage-every-tss": Readout(0.0003199, 0.62, 0.46)}, (0.4, 4),
          "Apache 2.0", squash={"rnaseq": (0.75, 384.0), "cage": (1.0, 384.0)}),
    Model("enformer", "Enformer", "enf", 196_608, {"cage": Readout(0.001207, 0.58, 0.38), "cage-every-tss": Readout(None, 0.50, 0.30)}, (0.1, 1), "CC BY 4.0"))}
OTHER_NAMES = {"alphagenome1": "alphagenome", "ag": "alphagenome", "ag1": "alphagenome", "ag2": "alphagenome2"}


def find(model) -> Model:
    """The model with this name, or a model of one's own as it is."""
    if hasattr(model, "run") and hasattr(model, "choose"):
        return model
    if model is None:
        raise ValueError(f"choose a model: model={celltypes.join(map(repr, MODELS))}. e2g.models() compares them")
    key = "".join(c for c in str(model).lower() if c.isalnum())
    key = OTHER_NAMES.get(key, key)
    if key not in MODELS:
        near = difflib.get_close_matches(key, MODELS, n=1)
        raise ValueError(f"model={model!r} is not one of {celltypes.join(MODELS)}" + (f". Did you mean {near[0]!r}?" if near else ""))
    return MODELS[key]


def models():
    """The models: how accurate each one is, what it takes, and its cutoffs.

    Accuracy is the area under the precision-recall curve (auPRC) on the pairs of enhancer and gene that CRISPRi tested in
    K562 cells and in astrocytes. A perfect model gets 1; the distance between enhancer and gene gets 0.44 in K562 and 0.38 in
    astrocytes. The cutoff is the score that finds 70% of the enhancers validated in K562; a model that cannot see that many has none. The first readout of each model is the one
    it uses unless you choose, or the cell type has no data of that kind."""
    import pandas as pd

    def takes(minutes):
        return f"{minutes:.0f} min" if minutes >= 1 else f"{minutes * 60:.0f} s"

    return pd.DataFrame(
        [[m.name, celltypes.READOUT_NAMES[name], r.k562, r.astrocytes, r.cutoff, f"{m.window // 1000:,} kb", takes(m.minutes[0]), takes(m.minutes[1]),
          weights.describe(m.name), m.needs, m.licence] for m in MODELS.values() for name, r in m.readouts.items()],
        columns=["model", "readout", "auPRC in K562", "auPRC in astrocytes", "cutoff", "reads", "time per gene, 8 GB GPU", "time per gene, no GPU", "weights", "needs", "licence"]
    ).set_index("model")
