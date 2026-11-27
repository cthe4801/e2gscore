"""Rebuild the expert models' feature tables, experts/comparators/inputs/<stem>.tsv.gz, from the pinned public files.

    python3 experts/comparators/prepare_inputs.py              # rebuild and compare with the shipped tables
    python3 experts/comparators/prepare_inputs.py --out DIR    # rebuild and write the tables into DIR

The refit reads the shipped tables, so it needs no download; this shows where they come from (identical content;
identical bytes with the same zlib build). One row per pair of the screen (e2g/screens.py), in the same order:

    pair_id
    rE2G-DNase:<feature>, rE2G-extended:<feature>   ENCODE-rE2G's inputs
    EGrf:<feature>                                  EGrf's (and EGrf-extended's) inputs
    ABC                                             the ABC score, as published
    published:<model>                               each model's predictions as its authors released
                                                    them (other CV schemes; for reference only)

K562        rE2G features: ENCODE-rE2G's CRISPRi feature tables, preprocessed as its own code does
            (`engreitz_preprocessing` below). They cover the 10,412 pairs of Gschwind et al.'s preprint, of which
            the screen's 10,356 are a strict subset. EGrf features and published EGrf predictions: Green et al.'s
            K562 table. Published rE2G predictions: hold-one-chromosome-out, by the model of Gschwind et al.'s
            preprint.
astrocytes  EGrf features, ABC and the published EGrf / rE2G predictions: Green et al.'s astrocyte table, which
            holds the screen's 2,307 pairs in the screen's order. rE2G features: ENCODE's rE2G predictions for
            astrocytes (ENCFF440FMQ, DNase-seq + averaged Hi-C), overlapped with the screen's peaks by Green et al.;
            averaged over overlapping ENCODE elements, as Green et al. average the scores. 405 pairs have no
            overlapping ENCODE element: their rE2G features are empty (NaN) and their ABC score is 0.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))       # experts/, for e2g and comparators
import numpy as np                                                   # noqa: E402
import pandas as pd                                                  # noqa: E402

from comparators.models import EGRF_EXTENDED_K562, EGRF_NHA, INPUTS, RE2G_DNASE, RE2G_EXTENDED   # noqa: E402
from e2g.screens import load_screen, read_gz, tsv, write_gz         # noqa: E402
from e2g.sources import fetch                                        # noqa: E402

#: ENCFF440FMQ.bed columns (GenerateTrainingDataframe_Astrocytes.R); the first 4 are the screen's peak
ENCODE_COLUMNS = [
    "Enh.chr", "Enh.start", "Enh.end", "Enh", "Encode.Enh.chr", "Encode.Enh.start", "Encode.Enh.end",
    "Encode.Enh", "class", "Gene", "EnsID", "TargetGeneTSS", "isSelfPromoter", "CellType",
    "numTSSEnhGene", "distanceToTSS", "normalizedDNase_enh", "normalizedDNase_prom", "numNearbyEnhancers",
    "sumNearbyEnhancers", "ubiquitousExpressedGene", "numCandidateEnhGene", "3DContactAvgHicTrack2",
    "3DContactAvgHicTrack2_squared", "activityEnhDNaseOnlyAvgHicTrack2_squared",
    "activityPromDNaseOnlyAvgHicTrack2", "ABCScoreDNaseOnlyAvgHicTrack2", "rE2G.DNaseOnly.Score"]


def match(table, keys, want, what):
    """Row positions of `want` (tuples) in `table`'s `keys` columns; every one must be found once."""
    index = {k: i for i, k in enumerate(zip(*(table[c] for c in keys)))}
    assert len(index) == len(table), f"{what}: duplicate keys"
    rows = [index.get(k) for k in want]
    assert None not in rows, f"{what}: {rows.count(None)} pairs not found"
    return np.array(rows)


def engreitz_preprocessing(table, tss):
    """ENCODE-rE2G's `dataset_preprocessing` (karbalayghareh/ENCODE-E2G, encode_e2g.py): genes must
    be in the TSS annotation (all are, for these pairs), inf/NaN become 0, and distanceToTSS is
    recomputed as |enhancer midpoint - TSS midpoint| (integer division; the last TSS of a gene wins)."""
    assert table["measuredGeneSymbol"].isin(tss["gene"]).all()
    numeric = table.select_dtypes("number").columns
    table[numeric] = table[numeric].replace([np.inf, -np.inf], np.nan).fillna(0)
    midpoint = {g: (s + e) // 2 for g, s, e in zip(tss["gene"], tss["start"], tss["end"])}
    enhancer_mid = (table["chromStart"] + table["chromEnd"]) // 2
    table["distanceToTSS"] = (enhancer_mid - table["measuredGeneSymbol"].map(midpoint)).abs()
    return table


def k562():
    pairs = load_screen("k562")
    want = list(zip(pairs["chrom"], pairs["enhancer_start"], pairs["enhancer_end"], pairs["gene_symbol"]))
    engreitz_key = ["chrom", "chromStart", "chromEnd", "measuredGeneSymbol"]
    out = pairs[["pair_id"]].copy()
    tss = pd.read_csv(fetch("re2g_tss"), sep="\t", header=None).iloc[:, :4]
    tss.columns = ["chr", "start", "end", "gene"]
    for model, source, features in (("rE2G-DNase", "re2g_dnase_features", RE2G_DNASE),
                                    ("rE2G-extended", "re2g_extended_features", RE2G_EXTENDED)):
        raw = pd.read_csv(fetch(source), sep="\t", low_memory=False)
        table = raw.iloc[match(raw, engreitz_key, want, model)].reset_index(drop=True)
        assert (table["Regulated"].astype(int) == pairs["significant"]).all()
        table = engreitz_preprocessing(table, tss)
        for f in features:
            out[f"{model}:{f}"] = table[f].astype(float).to_numpy()
        if model == "rE2G-extended":
            abc = raw["ABCScore"].to_numpy(float)[match(raw, engreitz_key, want, "ABC")]

    green = pd.read_csv(fetch("green_k562"), low_memory=False)
    green["chrom"] = "chr" + green["Enh.chr"].astype(str)
    # Green et al. updated some gene symbols; `Original.Gene` keeps the benchmark's own
    g = green.iloc[match(green, ["chrom", "Enh.start", "Enh.end", "Original.Gene"], want, "EGrf")]
    assert (g["Significant_NegEffectSize"].astype(int).to_numpy() == pairs["significant"].to_numpy()).all()
    for f in EGRF_EXTENDED_K562:
        out[f"EGrf:{f}"] = g[f].astype(float).to_numpy()
    out["ABC"] = abc

    for model, source, column in (("rE2G-DNase", "gschwind_predictions_dnase", "ENCODE-E2G.Score"),
                                  ("rE2G-extended", "gschwind_predictions_extended", "ENCODE-E2G_Extended.Score")):
        p = pd.read_csv(fetch(source), sep="\t", low_memory=False)
        out[f"published:{model}"] = p[column].to_numpy(float)[match(p, engreitz_key, want, model)]
    out["published:EGrf"] = g["EGrf"].to_numpy(float)
    out["published:EGrf-extended"] = g["EGrf.Extended"].to_numpy(float)
    return out


def nha():
    pairs = load_screen("nha")
    green = pd.read_csv(fetch("green_nha"), low_memory=False)
    assert (green["Enh.Pos"] + "|" + green["EnsID"]).tolist() == \
           (pairs["enhancer_id"] + "|" + pairs["gene_id"]).tolist(), "row order differs from the screen's"
    assert (green["HitPermissive_NegZ"].astype(int) == pairs["significant"]).all()
    out = pairs[["pair_id"]].copy()

    encode = pd.read_csv(fetch("encode_astrocyte_re2g"), sep="\t", header=None, names=ENCODE_COLUMNS)
    encode = encode[encode["EnsID"].notna()].copy()
    encode["ubiquitousExpressedGene"] = (encode["ubiquitousExpressedGene"].astype(str).str.upper() == "TRUE").astype(float)
    encode = encode.groupby(["Enh", "EnsID"])[RE2G_DNASE].mean()      # average overlapping ENCODE elements
    covered = [k in encode.index for k in zip(green["Enh"], green["EnsID"])]
    assert covered == green["ENCODE_overlap.Exists"].astype(bool).tolist()
    features = encode.reindex(list(zip(green["Enh"], green["EnsID"])))
    for f in RE2G_DNASE:
        out[f"rE2G-DNase:{f}"] = features[f].to_numpy()                # NaN where no ENCODE element
    for f in EGRF_NHA:
        out[f"EGrf:{f}"] = green[f].astype(float).to_numpy()
    out["ABC"] = green["ABCScore_ENCODE"].fillna(0).to_numpy(float)
    out["published:EGrf"] = green["EGrf"].to_numpy(float)
    out["published:rE2G-DNase (K562-trained)"] = green["rE2G.DNAseOnly"].fillna(0).to_numpy(float)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, help="also write the rebuilt tables into this folder")
    out = ap.parse_args().out
    differ = []
    for stem, build in (("k562", k562), ("nha", nha)):
        table = build()
        text = tsv(table)
        same = text == read_gz(INPUTS / f"{stem}.tsv.gz")
        print(f"{stem}.tsv.gz: {len(table):,} rows x {table.shape[1] - 1} columns, "
              f"{'identical to' if same else 'DIFFERS from'} the shipped table")
        if not same:
            differ.append(stem)
        if out:
            out.mkdir(parents=True, exist_ok=True)
            write_gz(out / f"{stem}.tsv.gz", text)
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
