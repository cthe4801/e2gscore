#!/usr/bin/env python3
"""check_screen.py -- a screen's pair table against what the engine and the evaluator read. No model, no genome.

    python3 scripts/check_screen.py --screen myscreen [--addon myscreen] [--gencode v50]
    python3 scripts/check_screen.py --table inputs/myscreen.hg38.tsv.gz [--key gene_symbol] [--gencode v50]

A run builds its model before it reads the screen, so without this a table error surfaces only once the model, its
weights and the genome are in place. The table has one row per tested pair, tab-separated (gzip allowed):

    gene_id | gene_symbol   the gene key (register_screen's `key`), never empty
    chrom                   the hg38 name, with 'chr'
    enhancer_start, enhancer_end, enhancer_id    the element; score tables write enhancer_id as `enhancer`
    tss                     the gene's TSS: the engine reads one per gene, the tss of its first row
    distance                the element midpoint ((start + end) // 2) minus tss, either sign, within 2 bp
    significant             the label, 0 or 1
    screen                  (optional) the screen's name; a table at another TSS rule names its screen and keeps the
                            screen's own distance in distance_screen, and is evaluated on that screen

Errors (exit 1): a missing column, an empty key, a coordinate that is not an integer, a label other than 0 or 1, a
chromosome without 'chr', a distance more than 2 bp from the midpoint's, a pair listed twice with different labels or
distances, a gene GENCODE cannot resolve (score_eg.load_screen refuses it), a symbol whose rows lie on a chromosome
where GENCODE has no record of it (the engine resolves a symbol on its first row's chromosome and pairs every row of
the gene with that record), and a TSS-rule table whose pairs or labels are not its screen's.
Reported only: identical repeats (one pair to the evaluator, scored twice by the engine) and genes whose rows carry
different TSSs (every row is scored from the first row's).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
import score  # noqa: E402  registers the add-ons' screens, as a score.py run does; loads --addon modules
import score_eg as S  # noqa: E402
import registry  # noqa: E402  (score put addons/ on the path)
import evaluate as E  # noqa: E402  the evaluator's pair-table and TSS-rule resolution

COLUMNS = ("chrom", "enhancer_start", "enhancer_end", "enhancer_id", "tss", "distance", "significant")
INTEGERS = ("enhancer_start", "enhancer_end", "tss", "distance")


def _open(path):
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path)


def read(path):
    with _open(path) as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def rows_at(lines) -> str:
    n = len(lines)
    return f"{n:,} row{'' if n == 1 else 's'} (line {', '.join(map(str, lines[:3]))}{', ...' if n > 3 else ''})"


def table_errors(rows, key, errors, notes):
    """The row-level contract; appends to errors and notes."""
    missing = [c for c in (key,) + COLUMNS if c not in rows[0]]
    if missing:
        errors.append(f"no column {', '.join(missing)}")
        return
    bad = {k: [] for k in ("key", "int", "label", "chrom", "distance")}
    pairs, first_tss, repeats, clash, moved = {}, {}, 0, [], {}
    for line, r in enumerate(rows, 2):
        if not r[key]:
            bad["key"].append(line)
        if r["chrom"][:3] != "chr":
            bad["chrom"].append(line)
        if r["significant"].strip() not in ("0", "1"):
            bad["label"].append(line)
        try:
            start, end, tss, dist = (int(r[c]) for c in INTEGERS)
        except ValueError:
            bad["int"].append(line)
            continue
        if abs(abs(dist) - abs((start + end) // 2 - tss)) > 2:
            bad["distance"].append(line)
        k, v = (r[key], r["enhancer_id"]), (r["significant"].strip(), abs(dist))
        if k in pairs:
            repeats += 1
            if pairs[k] != v:
                clash.append(line)
        pairs.setdefault(k, v)
        t0 = first_tss.setdefault(r[key], tss)
        if tss != t0:
            moved[r[key]] = max(moved.get(r[key], 0), abs(tss - t0))
    why = {"key": f"an empty {key}", "int": "a coordinate that is not an integer", "label": "a label other than 0 or 1",
           "chrom": "a chromosome without 'chr'", "distance": "a distance more than 2 bp from the element midpoint's"}
    errors += [f"{why[k]}: {rows_at(v)}" for k, v in bad.items() if v]
    if clash:
        errors.append(f"a pair repeated with another label or distance: {rows_at(clash)}")
    if repeats > len(clash):
        notes.append(f"pairs repeated identically ({repeats - len(clash):,} extra rows): the evaluator counts each "
                     "pair once, the engine scores it once per row")
    if moved:
        notes.append(f"{len(moved):,} genes have rows with another tss than their first row (largest shift "
                     f"{max(moved.values()):,} bp): the engine scores every pair of a gene from its first row's tss")


def rule_errors(rows, key, name, errors):
    """A TSS-rule table: the pairs and labels of the screen it names, with that screen's distance kept."""
    base = E.cohort_of(name)
    if base == name:
        return None
    path, base_key = E.pair_table(base)
    own = {(r[base_key], r["enhancer_id"]): (r["significant"].strip(), abs(int(r["distance"]))) for r in read(path)}
    rule = {(r[key], r["enhancer_id"]): (r["significant"].strip(), abs(int(r["distance_screen"]))) for r in rows}
    if rule != own:
        errors.append(f"names screen {base!r} (a TSS rule of it) but its pairs, labels or distance_screen differ "
                      f"from {path}'s")
    return base


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--screen", help="a registered screen")
    which.add_argument("--table", help="a pair table not registered yet")
    ap.add_argument("--key", default="gene_id", choices=("gene_id", "gene_symbol"),
                    help="with --table: the column its genes are keyed on (default gene_id)")
    ap.add_argument("--addon", action="append", default=[], metavar="MODULE",
                    help="import an add-on that registers the screen, as score.py --addon does (repeatable)")
    ap.add_argument("--gencode", default=S.PARAMS["gencode"].default, choices=S.PARAMS["gencode"].choices,
                    help="the GENCODE release the screen's runs use (default %(default)s)")
    a = ap.parse_args(argv)
    score.load_addons(a.addon)
    name = "unregistered-table" if a.table else a.screen
    if a.table:
        registry.register_screen(name, os.path.abspath(a.table), a.key)
    path, key = E.pair_table(name)

    rows, errors, notes = read(path), [], []
    if not rows:
        raise SystemExit(f"{path}: no rows")
    table_errors(rows, key, errors, notes)
    if errors:      # row errors are reported alone: the GENCODE pass below assumes well-formed rows
        print(f"{path}:")
        for e in errors:
            print(f"  ERROR {e}")
        print(f"check_screen: FAIL ({len(errors)} errors)")
        return 1
    base = rule_errors(rows, key, name, errors)

    theta = S.fill_defaults({"screen": name, "gencode": a.gencode})
    try:
        pairs = S.load_screen(theta)
    except S.ConfigError as exc:
        errors.append(f"GENCODE {a.gencode}: {exc}")
        pairs = []
    if key == "gene_symbol":
        _, by_symbol, _ = S._annotation_index(a.gencode, theta["exon_source"])
        away = sorted({(r[key], r["chrom"], ", ".join(sorted({d["chrom"] for d in by_symbol[r[key]]}))) for r in rows
                       if r[key] in by_symbol and S._record_by_symbol(r[key], r["chrom"], by_symbol) is None})
        errors += [f"symbol {s}: GENCODE {a.gencode} has it only on {o}, but rows put it on {c}; the engine resolves "
                   "a symbol on its first row's chromosome and pairs every row with that gene: correct the rows' "
                   "chromosome" for s, c, o in away]

    genes = {g.gid for _, g in pairs}
    print(f"{a.screen or a.table}: {len(pairs):,} of {len(rows):,} pairs scorable, {len(genes):,} genes, "
          f"{sum(r['significant'].strip() == '1' for r in rows):,} positives, keyed on {key}, GENCODE {a.gencode}"
          f"{f'; evaluated as screen {base!r}' if base else ''} ({path})")
    for n in notes:
        print(f"  table note  {n}")
    for e in errors:
        print(f"  ERROR {e}")
    print(f"check_screen: {'FAIL' if errors else 'PASS'} ({len(errors)} errors, {len(notes)} table notes)")
    return 1 if errors else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except S.ConfigError as exc:        # a wrong add-on name or a missing input is a message, not a traceback
        raise SystemExit(f"error: {exc}") from None
