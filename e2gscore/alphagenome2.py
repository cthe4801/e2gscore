"""AlphaGenome 2 through DeepMind's AlphaGenome API: the same job and the same result as engine.run().

The API returns how much each base of the 1 Mb around a gene contributes to its predicted expression in one cell type.
The engine then scores the enhancers from it as it does for every other model. Contributions are kept on disk, so each
gene and cell type is asked for once. Needs the `alphagenome` package and a key, free for non-commercial use:
https://deepmind.google.com/science/alphagenome
"""
from __future__ import annotations

import os
import re
import time

import numpy as np

from . import engine
from .home import home

#: what a readout is called in the API
OUTPUTS = {"rnaseq": "RNA_SEQ", "single-cell": "SC_GENE_EXPRESSION"}
#: the engine's settings that act after the model, so that they apply here too
SETTINGS = ("abs_map", "enh_agg", "enh_span", "gaussian_sigma", "gaussian_truncate", "normalise")
BATCH = 10
KEYS = "https://deepmind.google.com/science/alphagenome"
KEY_HELP = (f"AlphaGenome 2 needs an API key, free for non-commercial use: {KEYS}. Put it in the environment variable "
            "ALPHAGENOME_API_KEY, or pass api_key=")


def run(job, client=None):
    S, _ = engine.load()
    if "-ism-" in job["config"]:
        raise ValueError("AlphaGenome 2's API gives gradients only: leave method out")
    refused = sorted(set(job["settings"]) - set(SETTINGS))
    if refused:
        raise ValueError(f"AlphaGenome 2 runs on DeepMind's servers, so {', '.join(refused)} cannot be changed here; "
                         f"these can: {', '.join(SETTINGS)}")
    theta = engine.settings(S, dict(job, model="alphagenome", tracks={"assay": "rnaseq"}), "astrocytes")
    condition, output = job["tracks"]["index"][0], OUTPUTS[job["tracks"]["assay"]]
    out = []
    for g, elements, (start, contributions, signal) in zip(
            job["genes"], job["elements"], gradients(job, condition, output, client)):
        window, cache = S.Window(start=start, length=len(contributions)), S.PostMapCache()
        if elements is None:
            elements = engine.tiles(max(0, start), start + len(contributions), *job["tile"])
        score, reached = [], []
        for a, b in elements:
            e = S.Enhancer(g[2], a, b, "")
            inside = 0 <= e.mid() - start < len(contributions)
            reached.append(inside)
            score.append(float(S.reduce_pair(contributions, e, window, theta, cache=cache)) if inside else None)
        exons = sum(max(0, min(b, start + len(contributions)) - max(a, start)) for a, b in g[7])
        out.append({"gene": g[0], "window": [start, start + len(contributions)], "elements": elements, "score": score, "reached": reached,
                    "readable": True, "expression": _expression(signal, exons if output == "RNA_SEQ" else 1)})
    return out


def _expression(signal, bases):
    """The gene's predicted expression: the API gives the natural logarithm of its sum over the gene's exons."""
    return None if signal is None or not bases else float(np.exp(signal) / bases)


def _paths(job):
    """The file each gene's contributions are kept in."""
    condition, output = job["tracks"]["index"][0], OUTPUTS[job["tracks"]["assay"]]
    folder = home("alphagenome2", f"{condition}-{output}".replace(":", "_"))
    return [os.path.join(folder, g[0] + ".npz") for g in job["genes"]]


def missing(job):
    """(gene, its file) for the genes the API has not been asked about."""
    return [(g[0], path) for g, path in zip(job["genes"], _paths(job)) if not os.path.exists(path)]


def gradients(job, condition, output, client=None):
    """(start of the window, contribution of each base, log of the gene's prediction) for every gene of the job, from the disk or the API."""
    todo = missing(job)
    for k in range(0, len(todo), BATCH):
        client = client or connect(job.get("api_key"))
        from alphagenome.models.v2 import dna_client, dna_output
        ids = [gene for gene, _ in todo[k:k + BATCH]]
        ask = dict(requested_output=getattr(dna_output.OutputType, output), conditions=[condition] * len(ids),
                   sequence_length=dna_client.SEQUENCE_LENGTH_1MB, progress_bar=False)
        replies = _patiently(lambda: client.predict_interval_gradients_batch(ids, **ask))
        for (_, path), r in zip(todo[k:k + BATCH], replies):
            part = f"{path}.{os.getpid()}"                  # renamed when complete: runs may share this folder
            with open(part, "wb") as fh:
                np.savez_compressed(fh, start=r.interval.start, signal=r.scalar_score,
                                    contributions=np.asarray(r.gradients, np.float32).sum(axis=1))
            os.replace(part, path)
    for path in _paths(job):
        with np.load(path) as z:
            yield int(z["start"]), z["contributions"].astype(np.float64), float(z["signal"]) if "signal" in z else None


def connect(api_key=None):
    key = api_key or os.environ.get("ALPHAGENOME_API_KEY")
    if not key:
        raise ValueError(KEY_HELP)
    from alphagenome.models.v2 import dna_client
    return _patiently(lambda: dna_client.create(key, timeout=60))


def _patiently(ask):
    """An answer from DeepMind's servers, after a few tries: they can be busy."""
    for wait in (10, 60, 0):
        try:
            return ask()
        except Exception as exc:                            # the client raises many kinds: network, quota, a wrong key
            if not wait or re.search("api.?key|unauthenticated|permission.?denied", str(exc), re.I):
                raise ValueError(f"AlphaGenome 2's servers gave no answer ({type(exc).__name__}: {str(exc)[:300]}). Check your "
                                 "internet connection and your key") from exc
            time.sleep(wait)
