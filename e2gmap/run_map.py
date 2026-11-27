#!/usr/bin/env python3
"""
run_map.py -- the whole enhancer-gene map pipeline on one machine for a list of genes:

    plan  ->  run (the shards one after another, or one process per GPU)  ->  build the part  ->  derive

Environment: e2gmap/requirements.txt and ALPHAGENOME_PT_WEIGHTS=/path/to/alphagenome.pth. The genome is an indexed
hg38 FASTA. Run from the repository root.

    # the genes of the published map, every readout, on every visible GPU (plan first: GPU-hours, disk, cutoffs)
    python3 e2gmap/run_map.py --genes inputs/map_genes_c1.txt --fasta hg38.fa --out map_c1 --plan-only
    python3 e2gmap/run_map.py --genes inputs/map_genes_c1.txt --fasta hg38.fa --out map_c1 --comparators DIR

    # a test on a CPU: two genes, the K562 default readout and one other readout of each assay (15 to 40 minutes a
    # gene on 8 CPU cores, about 55 GB of memory at its peak)
    printf "ENSG00000184897\\nENSG00000171223\\n" > two_genes.txt
    python3 e2gmap/run_map.py --genes two_genes.txt --fasta hg38.fa --out map_test --devices cpu --threads 8 \\
        --readouts 2 --comparators none --campaign C0-test

What it writes in --out:
    map-config.yaml   the configuration that ran: e2gmap/configs/map-ag-registry.yaml with the options below
    plan.json         the readout catalog, the genes in plan order, the shards, and whether derive can set the cutoffs
    genes/            one HDF5 file per gene (map_mode.py run); ledger/ (failures), screen_truth/ (screen genes'
                      per-base gradients)
    shards/           a summary per complete shard
    release/          the release: the parts of the campaign (map_build.py part) and the derived products
                      (map_build.py derive: element index, pair summary, quantiles, calibration, link files, schema)

Running again with the same --out resumes: complete genes and shards are kept, a gene that failed is tried again (three
attempts, then it is marked skipped), and a built part is not built again. --comparators none writes "no call" in the
ENCODE-rE2G and ABC columns (a test, not a release). The link cutoffs come from the K562 screen's positives among the
genes; for genes with too few of them, give --cutoffs-from the catalog.json of a release scored with the same settings
(the run stops before computing anything otherwise, and refuses a release that records other settings).

Memory: the configuration's checkpoint plan assumes a GPU with about 140 GiB. On a smaller GPU use --checkpoints
(activation checkpoints for every gene: slower, the same computation); on a CPU they are always on. --plan-only
without --devices plans for GPUs. All 669 readouts cost one backward pass each per gene, so a CPU is for tests
(--readouts) only.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import map_mode as MM                                   # noqa: E402

MAP_MODE, MAP_BUILD = os.path.join(HERE, "map_mode.py"), os.path.join(HERE, "map_build.py")
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")     # numpy's threads in the shards


def write_config(a, devs):
    """The configuration of this run, written once; a resumed run must ask for the same one."""
    cfg = MM.load_cfg(a.config, a.genes, a.campaign)
    if a.checkpoints or any(d == "cpu" for _, d in devs):
        cfg["map"]["activation_checkpoints"] = True
    if a.readouts:                                      # per assay the K562 default and N - 1 others, as the canary
        cfg["map"]["readout_ids"] = [r["id"] for r in MM.canary_readouts(MM.readout_catalog(cfg, MM.track_metadata()),
                                                                          a.readouts)]
    path = os.path.join(a.out, "map-config.yaml")
    if os.path.exists(path):
        old = yaml.safe_load(open(path))
        if old != cfg:
            raise SystemExit(f"{path} exists with another configuration ({', '.join(MM.diff_keys(old, cfg)[:6])}): "
                             "use a new --out")
    else:
        os.makedirs(a.out, exist_ok=True)
        with open(path + ".part", "w") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False, width=120)
        os.replace(path + ".part", path)
    return path, cfg


def devices(spec):
    """[(CUDA_VISIBLE_DEVICES value or None, --device)]: one entry per worker process."""
    if spec == "cpu":
        return [(None, "cpu")]
    if spec is None:
        import torch
        n = torch.cuda.device_count()
        return [(str(i), "cuda") for i in range(n)] if n else [(None, "cpu")]
    return [(d.split(":")[-1], "cuda") for d in spec.split(",")]


def run_shards(a, cfg_path, n_shards, max_attempts, devs):
    """Every shard of the plan, at most one process per device at a time; a shard whose genes failed (exit 76) runs
    again until each gene is complete or skipped. Returns 0, or the exit code of a shard that stopped."""
    todo = [i for i in range(n_shards) if not os.path.exists(os.path.join(a.out, "shards", f"shard{i}.json"))]
    tries = {i: 0 for i in todo}
    free, running = list(devs), {}
    os.makedirs(os.path.join(a.out, "shards"), exist_ok=True)
    print(f"[{MM.now()}] {len(todo)} of {n_shards} shards to run on {[d for _, d in free]}"
          f"{' (CUDA_VISIBLE_DEVICES ' + ','.join(v for v, _ in free) + ')' if free[0][0] else ''}", flush=True)
    while todo or running:
        while todo and free:
            i, dev = todo.pop(0), free.pop(0)
            tries[i] += 1
            env = dict(os.environ, **({"CUDA_VISIBLE_DEVICES": dev[0]} if dev[0] is not None else {}),
                       **({k: str(a.threads) for k in THREAD_VARS} if a.threads else {}))
            cmd = [sys.executable, MAP_MODE, "run", "--config", cfg_path, "--shard", f"{i}/{n_shards}",
                   "--out", os.path.join(a.out, "shards", f"shard{i}.json"), "--gene-dir", os.path.join(a.out, "genes"),
                   "--fasta", a.fasta, "--device", dev[1]] + (["--time-limit", a.time_limit] if a.time_limit else []) \
                + (["--threads", str(a.threads)] if a.threads else [])
            running[subprocess.Popen(cmd, env=env)] = (i, dev)
        time.sleep(1)
        for p in [p for p in running if p.poll() is not None]:
            i, dev = running.pop(p)
            free.append(dev)
            if p.returncode == MM.EXIT_RETRY and tries[i] < max_attempts:
                todo.append(i)                          # its failed genes again; the ledger counts the attempts
            elif p.returncode != 0:
                for q in running:
                    q.wait()
                why = ("the time limit" if p.returncode == MM.EXIT_INCOMPLETE else
                       "genes still failing" if p.returncode == MM.EXIT_RETRY else "an error (see above)")
                print(f"[{MM.now()}] shard {i} exited {p.returncode} ({why}): stopping; the ledger is in "
                      f"{os.path.join(a.out, 'ledger')}. Run again to resume.", flush=True)
                return p.returncode
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--genes", required=True, help="file of GENCODE v50 gene ids, one per line ('#' lines skipped)")
    ap.add_argument("--fasta", required=True, help="indexed hg38 FASTA")
    ap.add_argument("--out", required=True, help="output directory (resumable)")
    ap.add_argument("--config", default=MM.DEFAULT_CONFIG)
    ap.add_argument("--campaign", help="campaign id (default: the configuration's, C1)")
    ap.add_argument("--devices", help="cuda:0,cuda:1,... or cpu (default: every visible GPU, else the CPU)")
    ap.add_argument("--readouts", type=int, help="test: per assay only the K562 default readout and N-1 others "
                                                 "(default: every readout of the catalog)")
    ap.add_argument("--checkpoints", action="store_true", help="activation checkpoints for every gene")
    ap.add_argument("--threads", type=int, help="CPU threads of each shard process (default: all)")
    ap.add_argument("--time-limit", help="HH:MM:SS per shard process (map_mode.py run --time-limit); default none")
    ap.add_argument("--comparators", default="none",
                    help="directory of ENCODE-rE2G and ABC predictions (e2gmap/README.md), or none (default)")
    ap.add_argument("--cutoffs-from", metavar="CATALOG",
                    help="take the link cutoffs from the catalog.json of a release scored with the same settings "
                         "(map_build.py derive --cutoffs-from)")
    ap.add_argument("--plan-only", action="store_true", help="write the configuration and the plan, then stop")
    a = ap.parse_args(argv)
    if a.cutoffs_from:            # a wrong file, or a release of other settings, stops here, before anything is written
        import map_derive as MD
        MD.copied_cutoffs(a.cutoffs_from, MM.load_cfg(a.config, a.genes, a.campaign))
    a.out = os.path.abspath(a.out)
    devs = [(None, "cuda")] if a.plan_only and a.devices is None else devices(a.devices)
    cfg_path, cfg = write_config(a, devs)
    plan_path = os.path.join(a.out, "plan.json")
    if MM.main(["plan", "--config", cfg_path, "--write-catalog", plan_path]):
        return 1
    plan = json.load(open(plan_path))
    print(f"[{MM.now()}] {len(plan['genes'])} genes, {len(plan['readouts'])} readouts, {len(plan['shards'])} shards; "
          f"configuration {cfg_path}", flush=True)
    rel = os.path.join(a.out, "release")
    cat = os.path.join(rel, "catalog.json")
    cut = plan["cutoffs"]
    if not (a.cutoffs_from or cut["from_these_genes"] or (os.path.exists(cat) and json.load(open(cat)).get("cutoffs"))):
        why = (f"derive sets the link cutoffs at {cut['recall']:.0%} recall of {cut['screen']}, and these genes hold "
               f"{cut['positives']} of its positives, {cut['positives_in_window']} in reach of {cut['needed']} needed"
               f"{'' if cut['default_readouts'] else ', without the K562 default readouts'}: add genes of that screen, "
               "or give --cutoffs-from the catalog.json of a release scored with the same settings")
        if not a.plan_only:
            raise SystemExit(why)                       # before any GPU time, not after it
        print(f"note: {why}", flush=True)
    if a.plan_only:
        return 0
    rc = run_shards(a, cfg_path, len(plan["shards"]), cfg["map"]["max_attempts"], devs)
    if rc:
        return rc
    if not (os.path.exists(cat) and cfg["map"]["campaign"] in json.load(open(cat))["campaigns"]):
        rc = subprocess.call([sys.executable, MAP_BUILD, "part", "--config", cfg_path, "--gene-dir",
                              os.path.join(a.out, "genes"), "--release", rel])
        if rc:
            return rc
    rc = subprocess.call([sys.executable, MAP_BUILD, "derive", "--config", cfg_path, "--release", rel,
                          "--comparators", a.comparators]
                         + (["--cutoffs-from", os.path.abspath(a.cutoffs_from)] if a.cutoffs_from else []))
    if rc == 0:
        print(f"[{MM.now()}] done: {rel}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
