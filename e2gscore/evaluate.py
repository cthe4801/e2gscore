"""pr_curve(): how well the scores of a table find the links that are known to be real."""
from __future__ import annotations

import numpy as np

from .celltypes import join

#: how a label says that a pair is a real link
YES = {"1", "1.0", "true", "yes", "y", "t"}


def pr_curve(table, truth="validated", *, label=None, ax=None) -> float:
    """Draw the precision-recall curve of a table from score(), and return the area under it (auPRC).

        table = e2g.score(enhancers="pairs.tsv", cell_type="K562")          # pairs.tsv has a column that says which links are real
        e2g.pr_curve(table, "validated")

    Precision is how many of the pairs that a cutoff calls links are real, and recall is how many of the real ones it finds. A perfect model
    gets an area of 1; a random one gets the share of real pairs, which the dashed line shows.

    truth       the column of the table that says which pairs are real: True/False or 1/0
    label       a name for the curve
    ax          matplotlib's axes, to draw several curves in one picture: e2g.pr_curve(table, ax=ax, label="Borzoi")
    Pairs out of the model's reach count as the lowest score. Needs matplotlib."""
    if truth not in table:
        raise ValueError(f"the table has no column {truth!r} that says which links are real. It has {join(table.columns, 'and')}")
    real = table[truth].astype(str).str.strip().str.lower().isin(YES).to_numpy()
    if real.all() or not real.any():
        raise ValueError(f"{truth!r} must have both real links and others")
    recall, precision, area = _curve(real, table["score"].fillna(0).to_numpy(dtype=float))
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise ValueError("to draw the curve, run pip install matplotlib") from None
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 4.2))
        ax.axhline(real.mean(), color="0.6", linestyle="--", linewidth=1, label=f"random ({real.mean():.2f})")
        ax.set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1.02))
    ax.step(recall, precision, where="pre", label=f"{label + ': ' if label else ''}auPRC = {area:.2f}")
    ax.legend(frameon=False, loc="lower left")
    return area


def _curve(real, score):
    """(recall, precision, the area under them), at every cutoff; equal scores are taken together."""
    order = np.argsort(-score, kind="stable")
    y, s = real[order], score[order]
    last = np.r_[s[1:] != s[:-1], True]                 # of each group of equal scores
    hits, n = np.cumsum(y)[last], np.flatnonzero(last) + 1
    recall, precision = hits / y.sum(), hits / n
    area = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    return np.r_[0.0, recall], np.r_[precision[:1], precision], area
