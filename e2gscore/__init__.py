"""E2GScore: which enhancers control a gene, according to any sequence model.

    import e2gscore as e2g
    e2g.score("MYC", "K562", "peaks.bed")    # score enhancers for a gene
    e2g.predict_links("MYC", "K562")         # find a gene's enhancers
    e2g.profile("MYC", "K562")               # score all the DNA around a gene

models() lists the models, cell_types() the cell types and tissues, and tracks() a model's own tracks. install() sets a
model up on this computer, wrap() takes a model of your own, and save() writes a table, also for a genome browser, and
pr_curve() tests it against links that are known to be real. help() lists every setting and what it does.
"""
from .celltypes import cell_types, tracks
from .custom import wrap
from .environments import install
from .evaluate import pr_curve
from .explain import help  # noqa: F401, A004
from .catalog import models
from .files import save
from .scoring import predict_links, profile, score

__version__ = "0.1.0"
__all__ = ["cell_types", "install", "models", "pr_curve", "predict_links", "profile", "save", "score", "tracks", "wrap"]
