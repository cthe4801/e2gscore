#!/usr/bin/env python3
"""Fetch AlphaGenome 2 input gradients through the AlphaGenome API for every gene of the K562 and astrocyte CRISPRi
screens, and score each tested element with DeepMind's own `enhancer_scoring.score_enhancers` (sigma 300, 2,400 bp).

The API needs a key (https://deepmind.google.com/science/alphagenome) in ALPHAGENOME_API_KEY; it is never printed.
--dry-run needs no key, and neither does score_table.py, which reads what this writes.

    pip install -r scripts/alphagenome2/requirements.txt
    export ALPHAGENOME_API_KEY=...
    python3 scripts/alphagenome2/fetch.py --out ag2 --list-conditions     # writes ag2/supported_conditions.tsv
    python3 scripts/alphagenome2/fetch.py --out ag2 --dry-run             # arms and gene counts, no API calls
    python3 scripts/alphagenome2/fetch.py --out ag2 --pilot 5             # 5 genes per arm, timed
    python3 scripts/alphagenome2/fetch.py --out ag2                       # everything; a rerun resumes
    python3 scripts/alphagenome2/score_table.py --fetched ag2 --screen gschwind     # ag2_scores_k562.scores.tsv.gz

Per (arm, gene) it writes OUT/<arm>/<gene_id>.npz with:
    absgrad      float32 [L]   |sum_b grad|, the per-base score score_enhancers pools (mean-centred grad x one-hot)
    interval     chrom, start, end of the 1 Mb window (centred on the gene's median TSS by the API)
    scalar_score the objective: log of the gene's prediction averaged over the selected tracks
    tracks       track names used by the API for the objective
    pair_rows    row indices (into the screen table) of the tested elements of this gene
    dm_score     DeepMind score_enhancers gradient_score per tested element (NaN = midpoint outside the window)
About 18 GB for both screens. A batch that fails four times is listed at the end and the exit status is 1; a rerun
fetches only the genes still missing. Nothing here reads or writes anything outside the repository's inputs/ and OUT.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INPUTS = os.path.join(ROOT, "inputs")
SCREENS = {"gschwind": os.path.join(INPUTS, "gschwind.hg38.tsv.gz"), "green": os.path.join(INPUTS, "green.hg38.tsv.gz")}

# The arms, named as their OUT folders are: k562 is the gschwind screen, nha (normal human astrocytes) the green
# screen. An arm runs only if supported_conditions() reports its output as 'observed' for the condition, matching the
# preprint's "observed channels only" rule.
ARMS = {
    "k562-ref-rnaseq": ("gschwind", "EFO:0002067", "RNA_SEQ"),
    "k562-ref-scexpr": ("gschwind", "EFO:0002067", "SC_GENE_EXPRESSION"),
    "nha-ref-scexpr": ("green", "UBERON:0000955_CL:0000127", "SC_GENE_EXPRESSION"),
    "nha-ref-rnaseq": ("green", "UBERON:0000955_CL:0000127", "RNA_SEQ"),
}
TRIES = 4


def read_screen(screen: str) -> list[dict]:
    path = SCREENS[screen]
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def genes_and_pairs(rows: list[dict]) -> dict[str, list[int]]:
    by_gene: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_gene.setdefault(r["gene_id"].split(".")[0], []).append(i)
    return by_gene


def client():
    from alphagenome.models.v2 import dna_client
    key = os.environ.get("ALPHAGENOME_API_KEY")
    if not key:
        sys.exit("ALPHAGENOME_API_KEY is not set")
    return dna_client.create(key)


def list_conditions(out_dir: str) -> None:
    model = client()
    df = model.supported_conditions()
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "supported_conditions.tsv")
    df.to_csv(out, sep="\t", index=False)
    print(f"{len(df)} human reference conditions -> {out}")
    wanted = {c for _, c, _ in ARMS.values()}
    cols = list(df.columns)
    for _, row in df.iterrows():
        text = " ".join(str(row[c]) for c in cols)
        if any(w in text for w in wanted) or "CL:0000127" in text or "K562" in text:
            print({c: row[c] for c in cols})


def arm_status(model) -> dict[str, str]:
    """Imputation mode of each arm's output in its condition, from supported_conditions()."""
    df = model.supported_conditions()
    status = {}
    for arm, (_, cond, out) in ARMS.items():
        hit = df[df.apply(lambda r: cond in " ".join(str(v) for v in r.values), axis=1)]
        col = next((c for c in df.columns if c.lower() == out.lower()), None)
        status[arm] = "missing-condition" if hit.empty else (str(hit.iloc[0][col]) if col else "unknown-column")
    return status


def fetch(out_dir: str, arms: list[str], pilot: int | None, chunk: int, workers: int) -> dict[str, list[str]]:
    """Fetch and score every missing gene of each arm; returns arm -> the genes whose batch failed."""
    from alphagenome.data import genome
    from alphagenome.interpretation import enhancer_scoring
    from alphagenome.models.v2 import dna_client, dna_output

    model = client()
    status = arm_status(model)
    print("arm status:", json.dumps(status))
    timing, failed = {}, {}
    for arm in arms:
        screen, cond, outname = ARMS[arm]
        if status.get(arm) != "observed":
            print(f"[skip] {arm}: {outname} in {cond} is '{status.get(arm)}', not observed")
            continue
        rows = read_screen(screen)
        by_gene = genes_and_pairs(rows)
        genes = sorted(by_gene)
        odir = os.path.join(out_dir, arm)
        os.makedirs(odir, exist_ok=True)
        todo = [g for g in genes if not os.path.exists(os.path.join(odir, f"{g}.npz"))]
        if pilot:
            todo = todo[:pilot]
        print(f"[{arm}] {len(genes)} genes, {len(todo)} to fetch")
        lost, t_all, n_done = [], 0.0, 0
        out_type = getattr(dna_output.OutputType, outname)
        for k in range(0, len(todo), chunk):
            batch, res = todo[k:k + chunk], None
            for attempt in range(TRIES):
                try:
                    t0 = time.time()
                    res = model.predict_interval_gradients_batch(
                        batch, requested_output=out_type, sequence_length=dna_client.SEQUENCE_LENGTH_1MB,
                        conditions=[cond] * len(batch), progress_bar=False, max_workers=workers)
                    t_all += time.time() - t0
                    break
                except Exception as e:  # network or quota: back off and retry; after the last try the batch fails
                    print(f"  batch {k}: {type(e).__name__}: {str(e)[:200]}")
                    if attempt + 1 < TRIES:
                        time.sleep(30 * 2 ** attempt)
            if res is None:
                lost.extend(batch)
                continue
            for g, r in zip(batch, res):
                idx = by_gene[g]
                ivs = [genome.Interval(rows[i]["chrom"], int(rows[i]["enhancer_start"]), int(rows[i]["enhancer_end"]))
                       for i in idx]
                sc = enhancer_scoring.score_enhancers(r, ivs)
                absgrad = np.abs(np.asarray(r.gradients, dtype=np.float32).sum(axis=1)).astype(np.float32)
                tracks = list(r.track_metadata["name"]) if "name" in r.track_metadata else []
                path = os.path.join(odir, f"{g}.npz")
                # through a temporary name, so a run killed mid-write leaves no file a rerun takes as fetched
                # (a file handle, because numpy appends .npz to a name)
                with open(path + ".part", "wb") as fh:
                    np.savez_compressed(
                        fh, absgrad=absgrad,
                        interval=np.array([r.interval.chromosome, str(r.interval.start), str(r.interval.end)]),
                        scalar_score=np.float64(r.scalar_score), tracks=np.array(tracks, dtype=str),
                        pair_rows=np.array(idx), dm_score=sc["gradient_score"].to_numpy(dtype=np.float64))
                os.replace(path + ".part", path)
                n_done += 1
            print(f"  {min(k + chunk, len(todo))}/{len(todo)} genes, {t_all / max(n_done, 1):.1f} s per gene")
        timing[arm] = {"genes": n_done, "seconds": round(t_all, 1), "failed": lost}
        if lost:
            failed[arm] = lost
    os.makedirs(out_dir, exist_ok=True)
    tag = "pilot" if pilot else "full"
    with open(os.path.join(out_dir, f"fetch_{tag}_{time.strftime('%Y%m%d-%H%M')}.json"), "w") as fh:
        json.dump({"status": status, "timing": timing}, fh, indent=1)
    return failed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="folder for the per-gene gradients (about 18 GB for both screens)")
    ap.add_argument("--arms", nargs="*", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--pilot", type=int, help="fetch only this many genes per arm")
    ap.add_argument("--chunk", type=int, default=10, help="genes per API batch")
    ap.add_argument("--workers", type=int, default=5, help="concurrent requests within a batch")
    ap.add_argument("--list-conditions", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        for arm in a.arms:
            screen, cond, out = ARMS[arm]
            rows = read_screen(screen)
            g = genes_and_pairs(rows)
            done = sum(os.path.exists(os.path.join(a.out, arm, f"{x}.npz")) for x in g)
            print(f"{arm}: {screen} {len(rows)} pairs, {len(g)} genes ({done} fetched); condition {cond}, output {out}")
        return 0
    if a.list_conditions:
        list_conditions(a.out)
        return 0
    failed = fetch(a.out, a.arms, a.pilot, a.chunk, a.workers)
    for arm, genes in failed.items():
        print(f"FAILED {arm}: {len(genes)} genes not fetched (e.g. {genes[:5]}); rerun to fetch them")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
