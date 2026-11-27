#!/usr/bin/env python3
"""ism_strand_auto.py -- an ISM run's statistic tables at strand_mask auto, from its stored draws. No GPU.

    python3 score.py --config <cfg> --fasta hg38.fa --out run.scores.tsv --ism-draws run.ism_draws.npz
    python3 scripts/ism_strand_auto.py --config <cfg> --scores run.scores.tsv --draws run.ism_draws.npz \
        --statistics abs_diff,log_abs_diff,rel_abs_diff --prefix out/<run>STAT-A

Ten draws as five at seed 0 plus five at seed 1: run the config a second time with --set seed=1 and give each run's
table and draws, the seed-0 run's first. The rows are the seed-0 table's:

    python3 score.py --config <cfg> --set seed=1 --fasta hg38.fa --out run1.scores.tsv --ism-draws run1.ism_draws.npz
    python3 scripts/ism_strand_auto.py --config <cfg> --scores run.scores.tsv --scores run1.scores.tsv \
        --draws run.ism_draws.npz --draws run1.ism_draws.npz --statistics log_abs_diff --prefix out/<run>STAT10A

Writes <prefix>-<statistic>.scores.tsv for each statistic, in the run's row order and with its identity columns. A
sharded run (--shard i/n) passes its draw files as one quoted glob and its merged table (scripts/merge_shards.py) as
--scores.

This is scripts/ism_statistic_tables.py at --strand-mask auto by default (each pair's draws sliced to the tracks on
the gene's own strand or unstranded, then reduced at each statistic; two runs are concatenated along the shuffle axis,
the seed-0 run's draws first; --strand-mask off keeps every track), with the checks of two seeded runs below. Each
run's draw files are read once, for the checks and the reduction alike.

Checks, all fatal, before the reduction (ism_statistic_tables.py then checks that a single run's draws reproduce its
score column exactly, that the two runs agree on every wild type, and that every pair keeps a track):
  * each run's draws cover exactly the pairs the (seed-0) table has in the window, with ism_shuffles draws per pair;
  * with two runs: each run's draws reproduce its own table's score column exactly (the seed-1 table is optional),
    and the two runs' draws differ (identical draws would be one seed counted twice).

The log statistics call np.log, whose last bit can differ between numpy builds; a table re-derived under another
build than the one that wrote it agrees to about 1e-15 relative.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import score  # noqa: E402  registers the add-ons, as a score.py run does; loads --addon modules
import score_eg as S  # noqa: E402
import ism_statistic_tables as T  # noqa: E402

STATISTICS = ("abs_mean_diff", "abs_diff", "abs_mean_rel_diff", "rel_abs_diff", "log_mean_diff", "log_abs_diff")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="the ISM run's config")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="the run's overrides")
    ap.add_argument("--scores", action="append", required=True,
                    help="the run's score table; for two runs the seed-0 run's, then optionally the seed-1 run's")
    ap.add_argument("--draws", action="append", required=True,
                    help="the run's .ism_draws.npz, or a quoted glob of its shards; repeat for the seed-1 run")
    ap.add_argument("--statistics", default=",".join(STATISTICS))
    ap.add_argument("--strand-mask", choices=("off", "auto"), default="auto",
                    help="auto: the tracks on the gene's strand or unstranded (default); off: every track")
    ap.add_argument("--prefix", required=True, help="writes <prefix>-<statistic>.scores.tsv")
    ap.add_argument("--addon", action="append", default=[], metavar="MODULE",
                    help="an add-on that registers the run's screen, model or track set, as score.py --addon takes it "
                         "(repeatable)")
    a = ap.parse_args(argv)
    score.load_addons(a.addon)
    if len(a.draws) > 2 or len(a.scores) > len(a.draws):
        ap.error("give one run's table and draws, or two runs' draws (seed 0, then seed 1) with one or two tables")

    theta = S.fill_defaults(S.apply_overrides(S.load_config(a.config), a.set))
    S.validate(theta)
    if theta["method"] != "ism":
        raise SystemExit(f"{a.config}: method is {theta['method']!r}, not ism")
    tables = []
    for path in a.scores:
        with T._open(path) as fh:
            tables.append(list(csv.DictReader(fh, delimiter="\t")))
    reach = {(r["gene"], r["enhancer"]) for r in tables[0] if r["in_window"].strip().lower() in ("true", "1")}

    runs = [T.read_run(p) for p in a.draws]
    for pat, run in zip(a.draws, runs):
        if set(run) != reach:
            raise SystemExit(f"{pat}: draws and in_window disagree: {len(reach - set(run)):,} in-window pairs have "
                             f"no draws, {len(set(run) - reach):,} pairs have draws but are out of the window")
        bad = sum(d.shape[0] != theta["ism_shuffles"] for d, _ in run.values())
        if bad:
            raise SystemExit(f"{pat}: {bad:,} pairs do not hold ism_shuffles = {theta['ism_shuffles']} draws")
    print(f"draws: {len(runs)} run(s) cover exactly the {len(reach):,} in-window pairs", file=sys.stderr)

    if len(runs) == 2:
        for path, rows, run in zip(a.scores, tables, runs):
            shipped = {(r["gene"], r["enhancer"]): float(r["score"]) for r in rows}
            if not set(run) <= set(shipped):
                raise SystemExit(f"{path}: {len(set(run) - set(shipped)):,} pairs with draws are not in the table")
            worst = max([abs(float(np.mean(S.ism_reduce_draws(d, w, theta, tail=True))) - shipped[k])
                         for k, (d, w) in run.items()] + [0.0])
            if worst != 0.0:
                raise SystemExit(f"{path}: the run's draws do not reproduce its score column (worst {worst:.3e})")
        if all(np.array_equal(runs[0][k][0], runs[1][k][0]) for k in runs[0]):
            raise SystemExit("the two runs' draws are identical: the second run did not change the seed")
        print(f"two runs: {len(a.scores)} table(s) reproduced exactly by their run's draws; the runs' draws differ",
              file=sys.stderr)

    targv = ["--config", a.config, "--scores", a.scores[0], "--strand-mask", a.strand_mask,
             "--statistics", a.statistics, "--prefix", a.prefix]
    for s in a.set:
        targv += ["--set", s]
    for d in a.draws:
        targv += ["--draws", d]
    return T.main(targv)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except S.ConfigError as exc:
        raise SystemExit(f"error: {exc}") from None
