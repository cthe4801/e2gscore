#!/usr/bin/env python3
"""
tests/test_evaluate.py -- scripts/evaluate.py (its statistics, its bootstrap, its screen handling) and
scripts/compare_scores.py.

    python3 tests/test_evaluate.py          # numpy and PyYAML; a few seconds; writes only to a temporary folder

Checks:
  - average_precision on hand-computed rankings, with and without tied scores;
  - component blocks: connected components of the gene-enhancer graph, and the other units;
  - the bootstrap: each replicate's AP from per-block draw counts equals scoring the replicate's concatenated rows,
    bit for bit, on heavily tied random data and on non-finite scores; a seed gives the same result twice;
  - the screens: a table is evaluated on the screen it names (a TSS rule on its screen), a screen registered by
    --addon is evaluated like a shipped one, and tables of another screen, of different screens or of one name, and a
    pair table with a label other than 0 or 1, are refused, not reported as 0 pairs;
  - compare_scores.py passes a table against itself and fails an offset, a NaN, an empty cell, an infinity or a
    pair listed twice with different values;
  - the README's astrocyte example prints the README's two auPRCs.
"""
import contextlib
import csv
import io
import json
import math
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import evaluate as E  # noqa: E402
import compare_scores as C  # noqa: E402
import registry  # noqa: E402  (evaluate's `import score` put addons/ on the path)

FAILS = []


def check(name, cond):
    print(("ok    " if cond else "FAIL  ") + name)
    if not cond:
        FAILS.append(name)


def run(argv):
    """evaluate.main(argv) -> (exit status or refusal message, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            status = E.main(argv)
        except SystemExit as exc:
            status = exc.code
    return status, out.getvalue(), err.getvalue()


def rows_oracle(s, y, comp, draws):
    """The replicate APs the evaluator defines: each drawn block's rows, concatenated in draw order."""
    out = []
    for dr in draws:
        sel = np.concatenate([np.flatnonzero(comp == b) for b in dr])
        if sel.size and 0 < y[sel].sum() < sel.size:
            out.append(E.average_precision(y[sel], s[sel]))
    return np.array(out)


def same(a, b):
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def test_average_precision():
    ap = E.average_precision
    check("AP of a ranking without ties: 1/2 x 1 + 1/2 x 2/3",
          math.isclose(ap([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1]), 0.5 + 0.5 * 2 / 3, rel_tol=1e-15))
    check("AP of all-tied scores is the prevalence", ap([1, 0, 1, 0], [0.5] * 4) == 0.5)
    check("a tie is one threshold: 1/2 x 1/3 + 1/2 x 2/4",
          math.isclose(ap([0, 1, 0, 1], [0.9, 0.5, 0.5, 0.1]), 0.5 / 3 + 0.25, rel_tol=1e-15))
    check("AP does not depend on the order of rows within a tie",
          ap([1, 0, 0], [0.5, 0.5, 0.9]) == ap([0, 1, 0], [0.5, 0.5, 0.9]) == 1 / 3)
    check("a perfect ranking scores 1", ap([0, 1, 1, 0], [0.1, 0.8, 0.9, 0.2]) == 1.0)
    check("no positive gives NaN", math.isnan(ap([0, 0], [0.3, 0.1])))


def test_blocks():
    keys = [("g1", "e1"), ("g2", "e1"), ("g3", "e2"), ("g3", "e3"), ("g4", "e4")]
    order, ids, blocks = E.gene_blocks(keys, "component")
    parts = sorted(sorted(order[i] for i in blocks[b]) for b in ids)
    check("components join genes that share an enhancer",
          parts == [[("g1", "e1"), ("g2", "e1")], [("g3", "e2"), ("g3", "e3")], [("g4", "e4")]])
    check("gene, enhancer and pair units give 4, 4 and 5 blocks",
          [len(E.gene_blocks(keys, u)[1]) for u in ("gene", "enhancer", "pair")] == [4, 4, 5])


def test_bootstrap():
    rng = np.random.default_rng(7)
    exact = finite_paths = 0
    trials = 120
    for t in range(trials):
        n = int(rng.integers(5, 300))
        comp = np.unique(rng.integers(0, int(rng.integers(1, 30)), n), return_inverse=True)[1].astype(np.int64)
        n_blocks = int(comp.max()) + 1
        y = (rng.random(n) < rng.random()).astype(np.int64)
        s = rng.integers(0, int(rng.integers(1, 10)), n).astype(float) * rng.choice([1.0, 0.1, 1e-300])
        if t % 3 == 0:
            s += rng.normal(size=n)
        if t % 4 == 0:
            s[rng.random(n) < 0.2] = -0.0
        draws = [rng.integers(0, n_blocks, n_blocks) for _ in range(int(rng.integers(0, 50)))]
        counts = np.zeros((len(draws), n_blocks))
        for i, dr in enumerate(draws):
            counts[i] = np.bincount(dr, minlength=n_blocks)
        s2 = s.copy()
        s2[rng.random(n) < 0.3] = np.inf
        with np.errstate(invalid="ignore"):            # inf - inf between tied infinite scores
            got = E.replicate_aps({"a": s, "b": s2}, y, comp, draws, counts)
            exact += same(got["a"], rows_oracle(s, y, comp, draws))
            finite_paths += same(got["b"], rows_oracle(s2, y, comp, draws))
    check(f"grouped replicate APs equal the concatenated rows' bit for bit ({exact}/{trials} tied random cells)",
          exact == trials)
    check(f"non-finite scores take the row path and agree too ({finite_paths}/{trials})", finite_paths == trials)

    keys = [(f"g{i // 3}", f"e{i // 2}") for i in range(60)]
    coh = {k: (int(i % 7 == 0), 1000 * i) for i, k in enumerate(keys)}
    arms = {"x": {k: (float(i % 5), True) for i, k in enumerate(keys)},
            "y": {k: (float(i % 3), i < 40) for i, k in enumerate(keys)}}
    r1, r2 = (json.dumps(E.evaluate(arms, coh, 200, 3, "score"), sort_keys=True) for _ in range(2))
    r3 = json.dumps(E.evaluate(arms, coh, 200, 4, "score"), sort_keys=True)
    check("one seed gives the same intervals twice; another seed other ones", r1 == r2 and r1 != r3)


def write_table(path, rows, screen=None):
    with open(path, "w", newline="") as fh:
        wr = csv.writer(fh, delimiter="\t", lineterminator="\n")
        wr.writerow((["screen"] if screen else []) + ["gene", "enhancer", "in_window", "score"])
        for i, (g, e) in enumerate(rows):
            wr.writerow(([screen] if screen else []) + [g, e, "True", (i * 7919) % 101 / 100])


def screen_pairs(name, n):
    path, key = E.pair_table(name)
    with E._open(path) as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        return [(r[key], r["enhancer_id"]) for _, r in zip(range(n), rd)]


def test_screens(tmp):
    green, k562 = screen_pairs("green", 300), screen_pairs("gschwind", 300)
    paths = {}
    for name, screen, pairs in (("a", "green", green), ("b", "green-mane", green), ("c", "gschwind", k562),
                                ("d", None, green), ("e", "myscreen", green)):
        paths[name] = os.path.join(tmp, f"{name}.scores.tsv")
        write_table(paths[name], pairs, screen)
    os.makedirs(os.path.join(tmp, "copy"))
    paths["a2"] = os.path.join(tmp, "copy", "a.scores.tsv")
    write_table(paths["a2"], green, "green")
    boot = ["--boot", "20"]

    status, out, err = run([paths["a"], paths["b"]] + boot)
    check("a screen and its TSS rule are one cohort (green, green-mane)",
          status == 0 and "300 pairs" in out and "cohort: astrocyte screen, 2,307 pairs / 133 positives" in err)
    status = run([paths["a"], paths["c"]] + boot)[0]
    check("tables of two screens are refused", isinstance(status, str) and "different screens" in status)
    status = run(["--screen", "gschwind", paths["a"]] + boot)[0]
    check("a table of another screen than --screen is refused",
          isinstance(status, str) and "scored on screen 'green'" in status)
    status = run([paths["d"]] + boot)[0]
    check("a table naming no screen is read as gschwind and refused when none of its pairs is there",
          isinstance(status, str) and "none of its pairs is in the gschwind screen" in status)
    status, out, _ = run(["--screen", "green", paths["d"]] + boot)
    check("--screen names the screen of a table without a screen column", status == 0 and "300 pairs" in out)
    status = run([paths["e"]] + boot)[0]
    check("an unregistered screen asks for its add-on", isinstance(status, str) and "--addon" in status)
    status = run([paths["a"], paths["a2"]] + boot)[0]
    check("two tables of one name are refused", isinstance(status, str) and "also named 'a'" in status)
    status, out, _ = run([paths["a"], paths["a"]] + boot)
    check("a table given twice (overlapping globs) is read once", status == 0 and "PAIRED" not in out)

    bad = os.path.join(tmp, "badlabels.tsv")
    with open(bad, "w") as fh:
        fh.write("gene_id\tenhancer_id\tsignificant\tdistance\nG1\tE1\t2\t100\nG1\tE2\t0\t200\n")
    registry.register_screen("test-bad-labels", bad)
    write_table(os.path.join(tmp, "bad.scores.tsv"), [("G1", "E1"), ("G1", "E2")], "test-bad-labels")
    status = run([os.path.join(tmp, "bad.scores.tsv")] + boot)[0]
    check("a pair table with a label other than 0 or 1 is refused",
          isinstance(status, str) and "a label is 0 or 1" in status)
    with open(os.path.join(tmp, "addon_test_screen.py"), "w") as fh:
        fh.write(f"import registry\nregistry.register_screen('test-addon', {E.pair_table('green')[0]!r})\n")
    write_table(os.path.join(tmp, "own.scores.tsv"), green, "test-addon")
    sys.path.insert(0, tmp)
    try:
        status, out, _ = run(["--addon", "addon_test_screen", os.path.join(tmp, "own.scores.tsv")] + boot)
    finally:
        sys.path.remove(tmp)
    check("--addon registers a screen of one's own, evaluated like a shipped one", status == 0 and "300 pairs" in out)

    small = os.path.join(tmp, "small.scores.tsv")
    write_table(small, green[:40], "green")
    status, _, err = run([small] + boot)
    big = run([paths["a"]] + boot)
    check("fewer than 30 independent blocks are warned about, more are not",
          status == 0 and "warning:" in err and big[0] == 0 and "warning:" not in big[2])


def compare(tmp, name, shipped, new):
    """compare_scores.main on two small tables (genes G0-G2) -> its exit status, or the exception it raised."""
    paths = []
    for tag, scores in (("shipped", shipped), ("new", new)):
        paths.append(os.path.join(tmp, f"{name}.{tag}.tsv"))
        with open(paths[-1], "w") as fh:
            fh.write("gene\tenhancer\tscore\n" + "".join(f"G{i % 3}\tE{i}\t{s}\n" for i, s in enumerate(scores)))
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            return C.main([paths[1], paths[0]])
        except Exception as exc:          # a crash is a failure too
            return exc


def test_compare_scores(tmp):
    base = ["0.5", "-1.25", "2.0", "3.5", "0.75", "-0.125"]

    def edit(i, v, row=base):
        return row[:i] + [v] + row[i + 1:]

    check("compare_scores: a table matches itself, and a 1% offset fails",
          compare(tmp, "same", base, base) == 0
          and compare(tmp, "off", base, [repr(float(s) * 1.01) for s in base]) == 1)
    check("compare_scores: NaN, an empty cell, inf or all-NaN against a number fails",
          [compare(tmp, n, base, new) for n, new in (("nan", edit(1, "nan")), ("empty", edit(1, "")),
                                                    ("inf", edit(1, "inf")), ("allnan", ["nan"] * 6))] == [1] * 4)
    check("compare_scores: NaN matches only NaN",
          [compare(tmp, "nan2", edit(1, "nan"), edit(1, "nan")), compare(tmp, "nan3", edit(1, "nan"), base)] == [0, 1])
    inf = edit(2, "inf")
    check("compare_scores: a shipped infinity is matched only by itself and widens no other pair's tolerance",
          [compare(tmp, "inf2", inf, inf), compare(tmp, "inf3", inf, base),
           compare(tmp, "inf4", inf, edit(5, "-0.25", inf))] == [0, 1, 1])
    dup = os.path.join(tmp, "dup.new.tsv")
    with open(dup, "w") as fh:          # the shipped value last, so reading only the last copy would pass
        fh.write("gene\tenhancer\tscore\nG0\tE0\t9.0\nG0\tE0\t0.5\n")
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            C.main([dup, os.path.join(tmp, "same.shipped.tsv")])
        refused = False
    except SystemExit as exc:
        refused = "twice" in str(exc.code)
    check("compare_scores: a pair listed twice with different values fails", refused)


def test_readme_example():
    tables = [os.path.join(ROOT, "scores", "preprint", "astrocytes", f"green-t1-{m}-cage-mane.scores.tsv.gz")
              for m in ("ag", "enf")]
    status, out, _ = run(tables + ["--boot", "20", "--no-deltas"])
    rows = [ln.split() for ln in out.splitlines() if ln.startswith("all ") and " All " in ln]
    check("the README's astrocyte example: auPRC 0.6187 and 0.3769 on 2,303 pairs",
          status == 0 and [(r[2], r[3], r[6]) for r in rows] ==
          [("green-t1-ag-cage-mane", "0.6187", "2,303"), ("green-t1-enf-cage-mane", "0.3769", "2,303")])


def main():
    test_average_precision()
    test_blocks()
    test_bootstrap()
    with tempfile.TemporaryDirectory() as tmp:
        test_screens(tmp)
        test_compare_scores(tmp)
    test_readme_example()
    print(f"{'FAILED: ' + str(len(FAILS)) if FAILS else 'OK'}: evaluate")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
