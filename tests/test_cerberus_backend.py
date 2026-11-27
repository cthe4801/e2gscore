#!/usr/bin/env python3
"""Gates for backend_cerberus / cerberus_register that need no GPU (the Hydra scan's Triton kernels do; those are
tests/weights/check_cerberus_backend.py). Needs the release's weights directory for 4.
    CERBERUS_WEIGHTS=<dir> python3 tests/test_cerberus_backend.py      (in the environment of requirements-cerberus.txt)
1. TRACKS      the shipped table is the release's (SHA-256); cerberus_track_sets() resolves the indices (pinned below),
               strands and transform constants from it, and refuses a table where a selected sample has lost a strand.
2. UNSQUASH    score_eg.unsquash and backend_borzoi._unsquash_torch ("new", exponent 0.5) equal baskerville's
               untransform_preds(unscale=True) row by row on the K562 RNA-seq and CAGE tracks, to 1e-12.
3. REGISTER    "cerberus", replicates 8 and cell_type "astrocytes-plus-sc" are legal; ModelMeta's geometry;
               make_backend hands CerberusBackend exactly the readout track set, for single-TSS CAGE, RNA-seq@exons
               and the astrocyte single-cell CAGE variant; attention is refused before the run.
4. HEAD        CerberusBackend (CPU, fold 0) builds only with TRITON_F32_DEFAULT=ieee; its narrow `_head` equals
               Calico's `Final` forward on the selected tracks (random embeddings, 1e-6); weights SHA-256-checked.
"""
import os
import sys
import tempfile

os.environ["TRITON_F32_DEFAULT"] = "ieee"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(HERE, "addons"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np  # noqa: E402
import torch  # noqa: E402

import backend_cerberus as B  # noqa: E402
from backends_shared import file_sha256  # noqa: E402

FAILED = []

#: The resolution (baskerville 34bfe56 releases/cerberus/targets_human.txt), pinned so a changed table or rule shows.
PINNED = {
    ("cage", "k562"): (1442, 1443, 2008, 2009),
    ("rnaseq", "k562"): (3149, 3150, 3151, 3152, 3153, 3154, 3155, 3156, 3257, 3258, 3491, 3492, 4065, 4066,
                         4098, 4099, 4284, 4285, 4411, 4412),
    ("cage", "astrocytes"): (1324, 1325, 1532, 1533),
    ("rnaseq", "astrocytes"): (3511, 3512, 3610, 3611),
}


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILED.append(name)


def main() -> int:
    rows = B.read_targets()
    tracks, strand, xform = B.cerberus_track_sets()

    # ---- 1. TRACKS ------------------------------------------------------------------------------
    check("the shipped track table is the release's (SHA-256)", file_sha256(B.TARGETS) == B.TARGETS_SHA256)
    for key, want in PINNED.items():
        check(f"{key} resolves to the pinned indices", tracks[key] == want, f"{tracks[key]}")
    sc = tracks[("cage", "astrocytes-plus-sc")]
    sc_ids = sorted({rows[i]["identifier"][:-1] for i in sc})
    check("astrocytes-plus-sc = the 2 FANTOM samples + 10 cage-sc astrocyte samples (24 tracks)",
          len(sc) == 24 and set(tracks[("cage", "astrocytes")]) <= set(sc)
          and sc_ids == sorted(["CNhs11960", "CNhs12117", "moody0"] + [f"moody{k}" for k in range(21, 30)]), f"{sc_ids}")
    check("strand of every declared track = its identifier's suffix, '+'/'-' in pairs",
          all(strand[i] == rows[i]["identifier"][-1] for s in tracks.values() for i in s)
          and all(sum(strand[i] == "+" for i in s) * 2 == len(s) for s in tracks.values()))
    check("transform constants: RNA-seq (0.3, 0.5, None), CAGE (1.0, 0.5, None)",
          all(xform[k] == ((0.3 if k[0] == "rnaseq" else 1.0), 0.5, None) for k in tracks), f"{xform}")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        text = open(B.TARGETS).read().splitlines()
        drop = 1 + PINNED[("cage", "k562")][1]                           # header + row index: CNhs11250-
        fh.write("\n".join(l if i != drop else l.replace("CNhs11250-", "CNhs11250x") for i, l in enumerate(text)) + "\n")
    try:
        B.cerberus_track_sets(fh.name)
        refused = False
    except ValueError as e:
        refused = "lacks a strand" in str(e) or "unstranded" in str(e)
    os.unlink(fh.name)
    check("a K562 CAGE sample that loses its '-' row is refused", refused)

    # ---- 2. UNSQUASH ----------------------------------------------------------------------------
    import score_eg as S
    import backend_borzoi as BB
    import pandas as pd
    from baskerville.dataset import untransform_preds
    tdf = pd.read_csv(B.TARGETS, sep="\t", index_col=0)
    rng = np.random.default_rng(0)
    for key in (("rnaseq", "k562"), ("cage", "k562")):
        idx = list(tracks[key])
        y = rng.uniform(0.0, 30.0, size=(len(idx), 7))
        ref = untransform_preds(torch.from_numpy(y.copy()), tdf.loc[idx], unscale=True).numpy()
        sc_, ex, cs = xform[key]
        rho = type("R", (), {"scale": sc_, "exponent": ex, "clip_soft": cs, "meta": type("M", (), {"transform_generation": "new"})()})()
        ours = S.unsquash(y, rho)
        mirror = BB._unsquash_torch(torch.from_numpy(y), sc_, ex, cs, "new").numpy()
        rel = float(np.max(np.abs(ours - ref) / np.maximum(np.abs(ref), 1e-12)))
        relm = float(np.max(np.abs(mirror - ref) / np.maximum(np.abs(ref), 1e-12)))
        check(f"{key}: score_eg.unsquash and _unsquash_torch == untransform_preds(unscale=True)",
              rel < 1e-12 and relm < 1e-12, f"{rel:.1e}, {relm:.1e}")

    # ---- 3. REGISTER ----------------------------------------------------------------------------
    import cerberus_register  # noqa: F401
    import tss_rules  # noqa: F401  (screens gschwind-mane and green-mane of the configs below)
    meta = S.MODEL_META["cerberus"]
    check("model, replicates and cell_type choices extended",
          "cerberus" in S.PARAMS["model"].choices and 8 in S.PARAMS["replicates"].choices
          and "astrocytes-plus-sc" in S.PARAMS["cell_type"].choices)
    check("ModelMeta: 786,432 bp, 32 bp bins, 24,576 bins, crop 0, 'new' transform, no attention",
          (meta.seq_len, meta.bin_size, meta.n_bins, meta.crop_bins, meta.transform_generation, meta.has_attention)
          == (786_432, 32, 24_576, 0, "new", False))
    real = B.CerberusBackend
    got = {}

    class Rec:
        def __init__(self, meta, theta, rho, device="cuda", narrow_tracks=None, **kw):
            got.update(narrow=tuple(narrow_tracks), rho=tuple(rho.tracks), kw=kw)

    def cfg(path, **over):
        return S.fill_defaults(dict(S.load_config(os.path.join(HERE, path)), **over))

    cage = "configs/preprint/unified-t1-S2n-cerberus-single-tss-logscalar-none-rafter-mane.yaml"
    rna = "configs/preprint/unified-t1-S3n-cerberus-gene-midpoint-rnaseq-tssnull-logscalar-none-rafter.yaml"
    cases = [("single-TSS CAGE", cfg(cage), set(tracks[("cage", "k562")])),
             ("RNA-seq@exons", cfg(rna), set(tracks[("rnaseq", "k562")])),
             ("NHA single-cell CAGE variant",
              cfg("configs/preprint/green-t1-cbr-cage-mane.yaml", cell_type="astrocytes-plus-sc"),
              set(tracks[("cage", "astrocytes-plus-sc")]))]
    B.CerberusBackend = Rec
    try:
        for name, th, want in cases:
            got.clear()
            S.validate(th)
            S.make_backend(th, "real", device="cpu")
            check(f"make_backend narrow set, {name}", set(got.get("narrow", ())) == want and not got.get("kw"),
                  f"{len(got.get('narrow', ()))} tracks")
    finally:
        B.CerberusBackend = real
    try:
        S.check_backend(dict(cfg(cage), method="attention"), object.__new__(B.CerberusBackend))
        refused = False
    except S.ConfigError:
        refused = True
    check("attention is refused before the run (IMPLEMENTS: forward, scalar_gradient)", refused)

    # ---- 4. HEAD --------------------------------------------------------------------------------
    th = cfg(cage, replicates=1)
    rho = S.resolve(th, meta)
    os.environ.pop("TRITON_F32_DEFAULT")
    try:
        B.CerberusBackend(meta, th, rho, device="cpu", narrow_tracks=rho.tracks)
        refused = False
    except S.ConfigError as e:
        refused = "TRITON_F32_DEFAULT" in str(e)
    os.environ["TRITON_F32_DEFAULT"] = "ieee"
    check("refuses to build without TRITON_F32_DEFAULT=ieee", refused)
    if not B.WEIGHTS:       # run_all.py reports the stop as a skip
        raise SystemExit("set CERBERUS_WEIGHTS: section 4 (HEAD) needs the release's weights directory; sections 1-3 "
                         + ("passed" if not FAILED else "FAILED: " + ", ".join(FAILED)))
    be = B.CerberusBackend(meta, th, rho, device="cpu", narrow_tracks=rho.tracks)
    check("fold 0 SHA-256 = pinned; head width 8,361 = targets rows",
          be._weights_rec[0]["sha256"] == B.FOLD_SHA256[0] and be.n_tracks_total == 8361 == len(rows))
    e = torch.randn(1, 1536, 50, generator=torch.Generator().manual_seed(1))
    tt = torch.as_tensor(sorted(set(tracks[("rnaseq", "k562")]) | set(tracks[("cage", "k562")])), dtype=torch.long)
    with torch.no_grad():
        ours = be._head(e, tt)
        full = be.model.heads_cov[0](e)[:, tt, :]
    # Mathematically exact (every step is pointwise in bins and the kernel-1 conv is per output channel); a
    # convolution over fewer output channels may still sum in another order, hence 1e-6 and not equality.
    rel = float(((ours - full).abs() / full.abs().clamp_min(1e-6)).max())
    check("narrow _head == Calico's Final forward on the selected tracks (rel <= 1e-6)", rel <= 1e-6,
          f"max rel {rel:.1e}, bit-identical {torch.equal(ours, full)}")
    prov = be.provenance()
    check("provenance records the SHA-256 of params.json and of the track table",
          prov["params_json_sha256"] == file_sha256(os.path.join(be.weights, "params.json"))
          and prov["targets_sha256"] == file_sha256(B.TARGETS))

    print(f"\n{'ALL PASS' if not FAILED else 'FAILED: ' + ', '.join(FAILED)}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
