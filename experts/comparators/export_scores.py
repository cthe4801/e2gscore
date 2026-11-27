"""Write the expert models' score tables from the refit's out-of-fold predictions, and check them.

    python3 experts/comparators/export_scores.py            # after train.py
    python3 experts/comparators/export_scores.py --check    # ... and compare with scores/preprint/experts/

One table per screen and model, experts/comparators/results/<stem>-<model>-hoco.scores.tsv.gz, in the score-table
format scripts/evaluate.py reads (gene, enhancer, score, in_window) and in the screen's row order. in_window is false
where the model lacks an input: such a pair scores 0, and evaluate.py's reachable support leaves it out.

--check compares each table with the shipped table of the same name. Genes, enhancers, row order and in_window must
be identical, and so must EGrf's scores. ENCODE-rE2G's logistic fit is unregularised and ill-conditioned, so its
refit moves with the BLAS library, the CPU kernel and the thread count; DRIFT bounds how far its scores may move.
The exit status is 1 if any table fails.
"""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # experts/, for e2g and comparators
from comparators.models import MODELS, RESULTS, load_features, scorable   # noqa: E402
from e2g.screens import ROOT, SCREENS, load_screen, read_gz, read_table, write_gz   # noqa: E402

SHIPPED = ROOT.parent / "scores" / "preprint" / "experts"
#: model -> its name in the table names, as the shipped tables spell it; a new model uses its own name in lower case
TAGS = {"rE2G-DNase": "re2g-dnase", "rE2G-extended": "re2g-ext", "EGrf": "egrf", "EGrf-extended": "egrf-ext"}
#: largest |refit - shipped| score per pair that --check accepts (0 for every other model): about twice the largest
#: drift measured across BLAS thread counts and CPU kernels with the pinned wheels (0.029 and 7.6e-4)
DRIFT = {"rE2G-extended": 0.05, "rE2G-DNase": 0.002}


def score_table(pairs, scores, in_window):
    rows = (f"{g}\t{e}\t{s:.9g}\t{'true' if w else 'false'}\n"
            for g, e, s, w in zip(pairs["gene_id"], pairs["enhancer_id"], scores, in_window))
    return "gene\tenhancer\tscore\tin_window\n" + "".join(rows)


def compare(name, text, model):
    """Compare a table with the shipped one of the same name; print the outcome and return whether it passes."""
    if not (SHIPPED / name).exists():
        print(f"{name:40} no shipped table to compare with")
        return True
    shipped = read_gz(SHIPPED / name)
    if text == shipped:
        print(f"{name:40} identical")
        return True
    new, old = ([row.split("\t") for row in t.splitlines()] for t in (text, shipped))
    if new[0] != old[0] or len(new) != len(old) or any(a[:2] + a[3:] != b[:2] + b[3:] for a, b in zip(new, old)):
        print(f"{name:40} genes, enhancers, row order or in_window differ   FAIL")
        return False
    diffs = [abs(float(a[2]) - float(b[2])) for a, b in zip(new[1:], old[1:])]
    diff = max(diffs, key=lambda d: (math.isnan(d), d), default=0.0)   # a NaN score is the largest difference
    allowed = DRIFT.get(model, 0)
    print(f"{name:40} max |score - shipped| {diff:.3g}, allowed {allowed:g}" + ("" if diff <= allowed else "   FAIL"))
    return diff <= allowed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="compare with the shipped tables in scores/preprint/experts/")
    check = ap.parse_args().check
    written, failed = [], 0
    for stem in SCREENS:
        pairs = load_screen(stem)
        features = load_features(stem, pairs)
        predictions = read_table(RESULTS / f"predictions_{stem}.tsv")
        assert predictions["pair_id"].equals(pairs["pair_id"]), f"predictions_{stem}.tsv: rerun train.py"
        for model, (_, columns) in MODELS[stem].items():
            name = f"{stem}-{TAGS.get(model, model.lower())}-hoco.scores.tsv.gz"
            text = score_table(pairs, predictions[model], scorable(features[columns].to_numpy(float)))
            write_gz(RESULTS / name, text)
            written.append(name)
            if check and not compare(name, text, model):
                failed += 1
    print(f"wrote {len(written)} tables to {RESULTS.relative_to(ROOT.parent)}/")
    if not check:
        return 0
    for name in sorted({p.name for p in SHIPPED.glob("*-hoco.scores.tsv.gz")} - set(written)):
        print(f"{name:40} shipped, but no model writes it   FAIL")
        failed += 1
    verdict = f"FAIL ({failed} table{'s' if failed > 1 else ''})" if failed else "PASS"
    print(f"export_scores --check: {verdict}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
