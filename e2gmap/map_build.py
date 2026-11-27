#!/usr/bin/env python3
"""
map_build.py -- the map's build step: the gene files of map_mode.py run -> the parts of one campaign, the catalog,
and the derived products. CPU only.

    python e2gmap/map_build.py part [--config e2gmap/configs/map-ag-registry.yaml] [--genes FILE] [--campaign C1] \
        --gene-dir DIR --release DIR
    python e2gmap/map_build.py derive --release DIR --comparators DIR|none [--config ...]
        [--recompute-cutoffs | --cutoffs-from CATALOG]

A release holds campaigns, each a batch of genes added once (the published map is C1); its parts come in three tiers:
the pair scores (tier1), the element activity (tier2) and the field (tier3). part writes, for the campaign's genes, in
plan order (one part per campaign):
  tier1/pairs/<C>.parquet      element_id, gene, window, window_start, mid, distance to the nearest TSS
  tier1/scores/<C>.h5          scores [P, R, 2] float32, rows in the order of the pairs table
  tier2/activity/<C>.h5        activity [E_owned, T] float32 and the element ids of its rows
  tier3/field/<C>.zarr         field [G, R, 2, 8192] float32, one chunk per gene window
  genes/<C>.parquet            gene_index, gene_id, symbol, chrom, strand, window_start, anchor
  genes/u/<C>.npy, genes/divisors/<C>.npy, readout_parts/<C>.h5 (the readout pieces and their predicted signals)
  readouts.parquet, tracks.parquet, elements.parquet (the fixed tables, written by the first campaign: a later one
                               must have the same readouts, tracks and elements, since its element ids index them)
  bridge/<gene>.h5             the first campaign's bridge set: whole gene files of a few genes (bridge_genes)
and adds the campaign to catalog.json with each part's sha256 (parts are only added, never replaced). Element owners,
and so the activity rows, are those of each campaign's own plan; elements.parquet names the first campaign's owners.
Every gene file is checked before anything is written: the fixed keys, readouts, score settings and elements of this
config and of the release's first campaign. derive rebuilds the derived products from all parts in the catalog: the
element index, the pair summary, the quantile knots, the calibration curves, the link files and the schema files
(map_derive.py). A gene marked skipped (three failed attempts) is listed in the catalog and has no rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))       # e2gmap/
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import map_mode as MM                                   # noqa: E402

FIXED_KEYS = ("model", "weights_md5", "genome_md5", "precision", "bin_size", "kernel_names", "divisor_names",
              "pseudocount", "readout_ids", "schema")
PER_CAMPAIGN = ("owner_gene", "window")                 # elements.parquet columns of the first campaign's plan


def sha256(path):
    h = hashlib.sha256()
    if os.path.isdir(path):                             # a zarr store: hash its files in name order
        for dp, dn, fn in sorted(os.walk(path)):
            dn.sort()
            for f in sorted(fn):
                h.update(os.path.relpath(os.path.join(dp, f), path).encode())
                with open(os.path.join(dp, f), "rb") as fh:
                    for blk in iter(lambda: fh.read(1 << 24), b""):
                        h.update(blk)
        return h.hexdigest()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def write_parquet(path, cols):
    import pyarrow as pa
    import pyarrow.parquet as pq
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(pa.table(cols), path + ".part")
    os.replace(path + ".part", path)


def fixed_tables(plan, catalog):
    """{file: columns} of readouts, tracks and elements parquet, the tables a release writes once."""
    df = MM.track_metadata()
    t = df[df.output_type.isin(["rna_seq", "cage", "dnase", "atac"]) & df.ontology_curie.notna()]
    E = plan.E
    return {
        "readouts.parquet": dict(
            readout_id=[r["id"] for r in catalog], assay=[r["assay"] for r in catalog],
            ontology=[r["ontology"] for r in catalog], biosample=[r["biosample"] for r in catalog],
            biosample_type=[r["biosample_type"] for r in catalog], life_stage=[r["life_stage"] for r in catalog],
            tracks_plus=[r["tracks"]["+"] for r in catalog], tracks_minus=[r["tracks"]["-"] for r in catalog],
            unit=[r.get("unit", r["id"]) for r in catalog], default=[bool(r.get("default", True)) for r in catalog],
            track=[r.get("track", r["tracks"]["+"][0] if len(r["tracks"]["+"]) == 1 else -1) for r in catalog],
            assay_title=[str(r.get("assay_title", "")) for r in catalog],
            strandedness=[str(r.get("strandedness", "")) for r in catalog],
            data_source=[str(r.get("data_source", "")) for r in catalog],
            endedness=[str(r.get("endedness", "")) for r in catalog]),
        "tracks.parquet": dict(
            output_type=list(t.output_type), track_index=[int(v) for v in t.track_index],
            assay=[str(v) for v in t.assay_title], strand=list(t.strand),
            strandedness=["unstranded" if s == "." else "stranded" for s in t.strand],
            read_ends=[str(v) for v in t.endedness], ontology=list(t.ontology_curie), biosample=list(t.biosample_name),
            life_stage=[str(v) for v in t.biosample_life_stage], data_source=[str(v) for v in t.data_source]),
        "elements.parquet": dict(
            element_id=np.arange(len(E.mid), dtype=np.int32), source=E.source, accession=E.accession,
            chrom=[MM.CHROMS[c] for c in E.chrom], start=E.start, end=E.end, cls=E.cls,
            owner_gene=[plan.genes[o].gid if o >= 0 else None for o in plan.owner],
            window=["centred" if o >= 0 else None for o in plan.owner])}          # the window label


def same_tables(rel, tables):
    """Refuse a campaign whose readouts, tracks or elements differ from the release's tables: its element ids and
    readout indices would point at the wrong rows. The owner columns are the first campaign's (PER_CAMPAIGN)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    for name, cols in tables.items():
        keep = [c for c in cols if c not in PER_CAMPAIGN]
        buf = pa.BufferOutputStream()                                    # through parquet, as the release's table went
        pq.write_table(pa.table({c: cols[c] for c in keep}), buf)
        have = pq.read_table(os.path.join(rel, name), columns=keep)
        if not pq.read_table(pa.BufferReader(buf.getvalue())).equals(have):
            raise SystemExit(f"{os.path.join(rel, name)} differs from this campaign's: a later campaign needs the "
                             "first one's readouts, tracks and elements")


def release_config(rel, cat):
    """The config of the release's first campaign as recorded: the catalog's, or for a catalog without one that of a
    bridge gene file; None when neither exists or can be read."""
    import h5py
    if cat.get("config") is not None:
        return cat["config"]
    for gid in cat.get("bridge") or []:
        path = os.path.join(rel, "bridge", f"{gid}.h5")
        if os.path.exists(path):
            with h5py.File(path, "r") as f:
                try:
                    return json.loads(f.attrs["config"])
                except (KeyError, ValueError):
                    return None
    return None


def release_settings(rel, cat):
    """The score settings of the release's first campaign (MM.recorded_settings of release_config); None when it
    records none this code can read."""
    config = release_config(rel, cat)
    return None if config is None else MM.recorded_settings(json.dumps(config))


def check_genes(a, cat, plan, catalog, settings, present):
    """Every refusal of a part, before anything is written. Each gene file must hold this config's readouts, score
    settings and elements (MM.run_mismatch), the campaign's id (or --regroup) and the fixed keys and activity tracks of
    the campaign's first gene file; the fixed keys must be the release's. Returns the fixed keys."""
    import h5py
    ids = json.dumps([r["id"] for r in catalog])
    camp = plan.cfg["map"]["campaign"]
    fixed = t2 = None
    for i in present:
        g, w = plan.genes[i], plan.windows[i]
        with h5py.File(os.path.join(a.gene_dir, f"{g.gid}.h5"), "r") as f:
            at, el = dict(f.attrs), f["pairs/element"][()]
        fx = {key: (at[key].item() if isinstance(at[key], np.generic) else at[key]) for key in FIXED_KEYS}
        fixed, t2 = fixed or fx, at["tier2_tracks"] if t2 is None else t2
        why = MM.run_mismatch(at, el, ids, settings, plan.E.in_window(g.chrom, w.start, w.start + plan.L))
        why = why or ("other fixed keys than the campaign's first gene file" if fx != fixed else None)
        why = why or ("other activity tracks than the campaign's first gene file" if at["tier2_tracks"] != t2 else None)
        why = why or (f"campaign {at['campaign']} in a {camp} build (--regroup builds it anyway)"
                      if at["campaign"] != camp and not a.regroup else None)
        if why:
            raise SystemExit(f"{g.gid}: the gene file does not belong to this part: {why}")
    if cat["fixed"] and fixed and cat["fixed"] != fixed:
        raise SystemExit("the campaign's fixed keys differ from the release's: "
                         + ", ".join(k for k in FIXED_KEYS if cat["fixed"].get(k) != fixed[k]))
    return fixed


def cmd_part(a):
    import h5py
    import zarr
    cfg = MM.load_cfg(a.config, a.genes, a.campaign)
    camp = cfg["map"]["campaign"]
    catalog = MM.readout_catalog(cfg, MM.track_metadata())
    plan = MM.Plan(cfg, cfg["map"]["shard_walltime"], catalog)
    R, B = len(catalog), plan.L // MM.GRID
    cat_path = os.path.join(a.release, "catalog.json")
    cat = json.load(open(cat_path)) if os.path.exists(cat_path) else dict(version="1.0", fixed=None, campaigns={})
    if camp in cat["campaigns"]:
        raise SystemExit(f"{camp} is in the catalog already: parts are only added")
    done = set().union(*(set(c["genes"]) for c in cat["campaigns"].values())) if cat["campaigns"] else set()
    genes = [i for i, g in enumerate(plan.genes) if g.gid not in done]                      # a gene in one campaign only
    if len(genes) != len(plan.genes):
        raise SystemExit(f"{len(plan.genes) - len(genes)} genes of {camp} are in the catalog already")
    present, skipped = [], []
    for i in genes:
        gid = plan.genes[i].gid
        if os.path.exists(os.path.join(a.gene_dir, f"{gid}.h5")):
            present.append(i)
        elif os.path.exists(os.path.join(a.gene_dir, f"{gid}.h5.skipped")):
            skipped.append(gid)
        else:
            raise SystemExit(f"{gid}: no gene file and no skip mark in {a.gene_dir}")
    settings = MM.score_settings(cfg)
    first = release_settings(a.release, cat) if cat["campaigns"] else None
    if cat["campaigns"] and first is None:              # a release without bridge files has nothing to read
        print(f"note: {a.release} records no readable configuration; this campaign's score settings are not compared "
              "with its first campaign's")
    elif first is not None and first != settings:
        raise SystemExit("this config's score settings differ from the release's first campaign: "
                         + ", ".join(MM.diff_keys(first, settings)[:6]))
    fixed = check_genes(a, cat, plan, catalog, settings, present)
    tables = fixed_tables(plan, catalog)
    if cat["campaigns"]:
        same_tables(a.release, tables)
    bridge = None
    if a.bridge and not cat["campaigns"]:                                 # the first campaign writes it
        import shutil
        bridge = bridge_genes(plan, present, a.gene_dir, a.bridge)
        os.makedirs(os.path.join(a.release, "bridge"), exist_ok=True)
        for gid in bridge:
            shutil.copy2(os.path.join(a.gene_dir, f"{gid}.h5"), os.path.join(a.release, "bridge", f"{gid}.h5"))
    if not cat["fixed"]:
        for name, cols in tables.items():
            write_parquet(os.path.join(a.release, name), cols)
    paths = {k: os.path.join(a.release, k) for k in (f"tier1/pairs/{camp}.parquet", f"tier1/scores/{camp}.h5",
                                                      f"tier2/activity/{camp}.h5", f"tier3/field/{camp}.zarr",
                                                      f"genes/{camp}.parquet", f"genes/u/{camp}.npy",
                                                      f"genes/divisors/{camp}.npy", f"readout_parts/{camp}.h5")}
    for p in paths.values():
        os.makedirs(os.path.dirname(p), exist_ok=True)
    G, P = len(present), int(sum(plan.n_pairs[i] for i in present))
    sc = h5py.File(paths[f"tier1/scores/{camp}.h5"] + ".part", "w")
    scores = sc.create_dataset("scores", (P, R, 2), "float32", chunks=(min(P, 1024), R, 2), compression="gzip",
                               compression_opts=1, shuffle=True)
    field = zarr.open_array(paths[f"tier3/field/{camp}.zarr"] + ".part", mode="w", shape=(G, R, 2, B),
                            chunks=(1, R, 2, B), dtype="float32", zarr_format=3)
    act = h5py.File(paths[f"tier2/activity/{camp}.h5"] + ".part", "w")
    parts = h5py.File(paths[f"readout_parts/{camp}.h5"] + ".part", "w")
    u = np.full((G, R), np.nan, np.float32)
    div = np.full((G, R, len(MM.S.DIVISOR_KINDS)), np.nan, np.float32)
    pairs = dict(element_id=[], gene=[], window=[], window_start=[], mid=[], distance_to_tss=[])
    act_ids, act_rows = [], []
    row, engines, t2 = 0, set(), None
    for k, i in enumerate(present):
        g = plan.genes[i]
        with h5py.File(os.path.join(a.gene_dir, f"{g.gid}.h5")) as f:
            at = dict(f.attrs)
            engines.add(at["engine_commit"])
            t2 = at["tier2_tracks"]                            # the activity columns: heads in order, then tracks
            el = f["pairs/element"][:]
            n = len(el)
            scores[row:row + n] = f["pairs/score"][:]
            mid = f["pairs/mid"][:]
            # distance to the nearest TSS: GENCODE's 1-based 5' ends against 0-based midpoints, as the engine
            tss = np.asarray(MM.T.tss_sets(plan.th["cage"]).get(g.gid, {}).get("all", [])) - int(at["window_start"])
            dist = (np.abs(mid[:, None] - tss[None, :]).min(axis=1) if len(tss) else np.full(n, -1)).astype(np.int32)
            pairs["element_id"].append(el)
            pairs["gene"].append(np.full(n, i, np.int32))
            pairs["window"] += ["centred"] * n
            pairs["window_start"].append(np.full(n, at["window_start"], np.int64))
            pairs["mid"].append(mid)
            pairs["distance_to_tss"].append(dist)
            field[k] = f["grad/field"][:]
            u[k], div[k] = f["readout/u"][:], f["grad/divisors"][:]
            act_ids.append(f["activity/element"][:])
            act_rows.append(f["activity/mean"][:])
            grp = parts.create_group(g.gid)
            for ds in ("readout/exons", "readout/tss", "readout/tss_pieces", "readout/exon_track_signal",
                       "readout/tss_track_signal"):
                grp.create_dataset(ds.split("/")[1], data=f[ds][:])
            row += n
    ids = np.concatenate(act_ids) if act_ids else np.zeros(0, np.int32)
    o = np.argsort(ids, kind="stable")
    act.create_dataset("element_id", data=ids[o])
    act.create_dataset("activity", data=(np.concatenate(act_rows) if act_rows else
                                         np.zeros((0, cfg["map"]["tier2_tracks"]), np.float32))[o],
                       compression="gzip", compression_opts=1, shuffle=True, chunks=True)
    if t2 is not None:                                         # the track of each activity column
        tracks = json.loads(t2)
        act.create_dataset("output_type", data=np.array([h for h, v in tracks.items() for _ in v], dtype="S"))
        act.create_dataset("track_index", data=np.array([t for v in tracks.values() for t in v], np.int32))
    for h in (sc, act, parts):
        h.close()
    write_parquet(paths[f"tier1/pairs/{camp}.parquet"], {k: (np.concatenate(v) if k != "window" else v)
                                                         for k, v in pairs.items()})
    write_parquet(paths[f"genes/{camp}.parquet"], dict(
        gene_index=np.array(present, np.int32), gene_id=[plan.genes[i].gid for i in present],
        symbol=[plan.symbol[plan.genes[i].gid] for i in present], chrom=[plan.genes[i].chrom for i in present],
        strand=[plan.genes[i].strand for i in present], window_start=[plan.windows[i].start for i in present],
        anchor=["exon-centroid"] * G))
    np.save(paths[f"genes/u/{camp}.npy"] + ".part.npy", u)
    np.save(paths[f"genes/divisors/{camp}.npy"] + ".part.npy", div)
    for key in (f"genes/u/{camp}.npy", f"genes/divisors/{camp}.npy"):
        os.replace(paths[key] + ".part.npy", paths[key])
    for key in (f"tier1/scores/{camp}.h5", f"tier2/activity/{camp}.h5", f"readout_parts/{camp}.h5", f"tier3/field/{camp}.zarr"):
        os.replace(paths[key] + ".part", paths[key])
    if bridge is not None:
        cat["bridge"] = bridge
    cat["fixed"] = cat["fixed"] or fixed
    if cat["campaigns"]:                                       # a later campaign makes a new minor version
        major, minor = cat["version"].split(".")
        cat["version"] = f"{major}.{int(minor) + 1}"
    else:                                                      # the first campaign's: a later one must share its settings
        cat["config"] = MM.public_config(cfg)
    cat["campaigns"][camp] = dict(version_added=cat["version"], genes=[plan.genes[i].gid for i in present], skipped=skipped,
                                  engine_commits=sorted(engines), built=time.strftime("%Y-%m-%d %H:%M:%S"),
                                  parts={k: dict(path=k, sha256=sha256(p)) for k, p in paths.items()})
    with open(cat_path + ".part", "w") as fh:
        json.dump(cat, fh, indent=1, default=str)
    os.replace(cat_path + ".part", cat_path)
    print(f"{camp}: {G} genes, {len(skipped)} skipped, {P:,} pairs, engines {sorted(engines)}")
    return 0


def bridge_genes(plan, present, gene_dir, n):
    """The bridge set, copied into the release with all base values: n genes of the campaign on the two strands, with
    the longest planned-checkpoint gene and one readout_truncated gene; the rest a seeded draw, half on each strand."""
    import h5py
    import random
    rng = random.Random(1)
    long_ = max(present, key=lambda i: plan.crop[i])
    trunc = [i for i in present if h5py.File(os.path.join(gene_dir, f"{plan.genes[i].gid}.h5")).attrs["readout_truncated"]]
    pick = [long_] + ([trunc[0]] if trunc and trunc[0] != long_ else [])
    for s in "+-":
        pool = [i for i in present if plan.genes[i].strand == s and i not in pick]
        pick += rng.sample(pool, max(0, min(len(pool), (n - len(pick) + 1) // 2 if s == "+" else n - len(pick))))
    return [plan.genes[i].gid for i in pick[:n]]


def cmd_derive(a):
    """The derived products from the base values of every campaign in the catalog (map_derive.py)."""
    import map_derive
    return map_derive.derive(a.release, a.config, a.comparators, a.recompute_cutoffs, a.tmp, a.cutoffs_from)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("part")
    p.add_argument("--config", default=MM.DEFAULT_CONFIG)
    p.add_argument("--genes")
    p.add_argument("--campaign")
    p.add_argument("--gene-dir", required=True)
    p.add_argument("--release", required=True)
    p.add_argument("--bridge", type=int, default=20, help="bridge-set size, written by the first campaign")
    p.add_argument("--regroup", action="store_true",
                   help="build gene files made under another campaign id under --campaign")
    d = sub.add_parser("derive")
    d.add_argument("--release", required=True)
    d.add_argument("--config", default=MM.DEFAULT_CONFIG, help="screens and TSS sets (the run config)")
    d.add_argument("--comparators", required=True,
                   help="DIR with encode_re2g/ and abc/ per-biosample tables (map_derive.py), or 'none' (tests only)")
    c = d.add_mutually_exclusive_group()
    c.add_argument("--recompute-cutoffs", action="store_true",
                   help="set the link cutoffs again from this release's K562-screen pairs (the version is unchanged)")
    c.add_argument("--cutoffs-from", metavar="CATALOG",
                   help="take the link cutoffs from the catalog.json of another release scored with the same settings "
                        "(engine settings and readout unit, compared when it records them) instead of setting them from "
                        "this release's K562-screen pairs (a map of genes without enough K562-screen positives needs it)")
    d.add_argument("--tmp", help="parent of a private work directory for the score arrays (~118 GB for C1 with 669 "
                                 "readouts); default: the parent of the release")
    a = ap.parse_args(argv)
    return cmd_part(a) if a.mode == "part" else cmd_derive(a)


if __name__ == "__main__":
    raise SystemExit(main())
