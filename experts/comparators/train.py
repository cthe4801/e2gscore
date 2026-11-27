"""Refit every expert model with hold-one-chromosome-out cross-validation; save the out-of-fold predictions.

    python3 experts/comparators/train.py

For each screen and model, each of the 23 chromosomes in turn is held out: the model is trained on the pairs of the
other 22 and predicts the held-out pairs. The pooled predictions go to
experts/comparators/results/predictions_<stem>.tsv (one column per model), which export_scores.py turns into score
tables.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"          # one BLAS thread: the ill-conditioned rE2G fits move with the thread count

import sys                                                           # noqa: E402
from pathlib import Path                                             # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # experts/, for e2g and comparators
import numpy as np                                                   # noqa: E402
from joblib import Parallel, delayed                                 # noqa: E402

from comparators.models import MODELS, RESULTS, load_features, scorable   # noqa: E402
from e2g.screens import SCREENS, hold_one_chromosome_out, load_screen   # noqa: E402


def cross_validate(learn, X, y, chrom):
    """Out-of-fold predictions, 0 for a pair the model cannot score. A chromosome with nothing to predict gets no
    fold. The folds are independent, so they run in parallel (one process per CPU core)."""
    ok = scorable(X)
    folds = [(test & ok, ~test & ok) for test in hold_one_chromosome_out(chrom) if (test & ok).any()]
    fitted = Parallel(n_jobs=-1)(delayed(learn)(X[train], y[train], X[test]) for test, train in folds)
    predictions = np.zeros(len(y))
    for (test, _), p in zip(folds, fitted):
        predictions[test] = p
    return predictions


def main():
    RESULTS.mkdir(exist_ok=True)
    for stem in SCREENS:
        pairs = load_screen(stem)
        features = load_features(stem, pairs)
        y, chrom = pairs["significant"].to_numpy(), pairs["chrom"].to_numpy()
        out = pairs[["pair_id"]].copy()
        for model, (learn, columns) in MODELS[stem].items():
            out[model] = cross_validate(learn, features[columns].to_numpy(float), y, chrom)
            print(f"{stem:5} {model:15} done", flush=True)
        out.to_csv(RESULTS / f"predictions_{stem}.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
