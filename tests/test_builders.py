#!/usr/bin/env python3
"""
tests/test_builders.py -- the input builders (scripts/build_*.py, scripts/tss_piece_*.py, scripts/builder_lib.py) on
the cases the shipped files do not exercise. No model and no download.

    python3 tests/test_builders.py          # base environment; the MANE builder's checks need pandas

Checks:
  - the strand(s) the measured route counts: both with the strand mask off, the gene's own with it on (the Borzoi and
    AlphaGenome astrocyte parents);
  - build_gschwind_full_table.py rebuilds the shipped table, --out writes it into a new folder and --check matches what
    it wrote; it and build_green_table.py refuse an --out without .gz before reading anything;
  - build_screen_tss_sets.py on a screen that an add-on registers under its .gz name, with a retired id of its own:
    refused without --addon, built with it; ids are read without their version, a reissued id reads its new id's
    transcripts, retired ids are left out, every set is as annotated; --check matches the file written;
  - build_screen_mane_table.py on a synthetic GTF: the MANE Select TSS, else the Ensembl canonical one, else the
    screen's own, from transcripts on the table's chromosome only; a table keyed on symbols is refused and nothing is
    written; a table without `significant` is refused before the GTF is read;
  - tss_piece_anchors.py's argument rules; tss_piece_cache.py --spans-only writes a shard and its manifest into a new
    folder; tss_piece_measured.py writes its table from that shard into a new folder, the same bytes under any name.
"""
import contextlib
import csv
import gzip
import io
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), ROOT, os.path.join(ROOT, "addons")]
CONFIGS = os.path.join(ROOT, "configs", "preprint")

FAILS = []


def check(name, cond):
    print(("ok    " if cond else "FAIL  ") + name)
    if not cond:
        FAILS.append(name)


def run(main, argv):
    """(exit status, everything printed) of a builder's main(argv)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            code = main(argv)
        except SystemExit as exc:
            code = exc.code
            if not isinstance(code, int):
                buf.write(f"{code}\n")
                code = 0 if code is None else 1
        except Exception as exc:        # reported as a failed check, not a crash of the whole test
            code = f"{type(exc).__name__}: {exc}"
    return code, buf.getvalue()


def write_gz(path, lines):
    with gzip.open(path, "wt") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def test_strands():
    import tss_piece_lib as P
    S = P.S
    for cfg in ("green-t1-brz-cage-mane", "green-t1-ag-cage-mane"):
        th = S.fill_defaults(S.load_config(os.path.join(CONFIGS, cfg + ".yaml")))
        got = {}
        for mask in ("off", "auto"):
            rho = S.resolve(P.arm_theta(dict(th, strand_mask=mask), "astrocytes"), S.MODEL_META[th["model"]])
            got[mask] = (P.used_strands(rho, "+"), P.used_strands(rho, "-"))
        check(f"{cfg}: both strands with the strand mask off, the gene's own with it on",
              got == {"off": ("both", "both"), "auto": ("+", "-")})


def test_tables(tmp):
    import build_green_table as G
    import build_gschwind_full_table as K
    code, out = run(K.main, ["--check"])
    check("build_gschwind_full_table.py --check: the shipped table rebuilds", code == 0 and "identical" in out)
    new = os.path.join(tmp, "k562", "new", "full.tsv.gz")
    code, _ = run(K.main, ["--out", new])
    code2, out = run(K.main, ["--check", "--out", new])
    check("build_gschwind_full_table.py --out makes its folder; --check matches what it wrote",
          code == 0 and code2 == 0 and "identical" in out)
    for i, (mod, argv, label) in enumerate(((K, [], "--out"), (K, ["--check"], "--check --out"),
                                            (G, ["--src", os.path.join(tmp, "absent.csv")], "--out"))):
        plain = os.path.join(tmp, f"plain{i}.tsv")
        code, out = run(mod.main, argv + ["--out", plain])
        check(f"{mod.__name__}.py {label} plain.tsv: refused, nothing read or written",
              code == 2 and "must end in .gz" in out and not os.path.exists(plain))


def test_tss_sets(tmp):
    import build_screen_tss_sets as T
    S = T.S
    with gzip.open(os.path.join(ROOT, "data", "gencode_v50_tssdefs.json.gz"), "rt") as fh:
        defs = {k.split(".")[0]: v for k, v in json.load(fh).items()}
    # a gene under a versioned id; a reissued id, whose v50 transcripts carry its new id; a gene a built-in add-on
    # retires (green's) and one the test's add-on retires
    gene, old = "ENSG00000112077", "ENSG00000148362"
    new = S.GENE_ID_ALIASES[old]
    table = write_gz(os.path.join(tmp, "sets_screen.hg38.tsv.gz"),
                     ["gene_id", gene + ".5", old, "ENSG00000241990", "ENSG00000999999"])
    with open(os.path.join(tmp, "sets_addon.py"), "w") as fh:
        fh.write("import registry as R\nimport score_eg as S\n"
                 f"R.register_screen('sets-test', {table!r})\n"
                 "R.put(S.GENE_ID_RETIRED, 'ENSG00000999999', 'retired by the test', 'GENE_ID_RETIRED')\n")
    lines, want = [], {}
    for key, gid in ((gene, gene), (old, new)):
        d = defs[gid]
        ts = sorted(d["all_tss"])
        for i, t in enumerate(ts):          # the first start is a basic MANE coding transcript, the others lncRNA
            lo, hi = (t, t + 50) if d["strand"] == "+" else (t - 50, t)
            attr = (f'gene_id "{gid}.1"; transcript_type "protein_coding"; tag "basic"; tag "MANE_Select";' if i == 0
                    else f'gene_id "{gid}.1"; transcript_type "lncRNA";')
            lines.append("\t".join([d["chrom"], "test", "transcript", str(lo), str(hi), ".", d["strand"], ".", attr]))
        want[key] = dict({k: ts[:1] for k in T.SETS}, all=ts)
    gtf = write_gz(os.path.join(tmp, "sets.gtf.gz"), lines)
    out = os.path.join(tmp, "sets", "new", "sets_screen.json")
    argv = ["--screen", "sets-test", "--gtf", gtf, "--out", out]
    code, msg = run(T.main, argv)
    check("build_screen_tss_sets.py: a screen no add-on registered is refused, naming --addon",
          code == 1 and "--addon" in msg and not os.path.exists(out))
    sys.path.insert(0, tmp)
    code, msg = run(T.main, argv + ["--addon", "sets_addon"])
    ok = code == 0 and os.path.exists(out)
    if ok:
        with open(out) as fh:
            ok = json.load(fh)["genes"] == want
    check("build_screen_tss_sets.py --addon: versioned, reissued and retired ids resolved as the engine does; "
          "every set as annotated", ok)
    code, msg = run(T.main, argv + ["--addon", "sets_addon", "--check"])
    check("build_screen_tss_sets.py --check matches the file it wrote", code == 0 and "identical" in msg)


def test_mane(tmp):
    try:
        import build_screen_mane_table as M
    except ImportError as exc:
        print(f"skip  build_screen_mane_table.py: {exc}")
        return
    gtf = os.path.join(tmp, "mane.gtf")
    with open(gtf, "w") as fh:
        for chrom, lo, hi, strand, gid, tag in (("chr1", 4000, 4500, "-", "ENSG00000000001", "Ensembl_canonical"),
                                               ("chr1", 4900, 5600, "-", "ENSG00000000001", "MANE_Select"),
                                               ("chr1", 7100, 8000, "+", "ENSG00000000002", "Ensembl_canonical"),
                                               ("chrY", 100, 900, "+", "ENSG00000000003", "MANE_Select")):
            fh.write(f'{chrom}\ttest\ttranscript\t{lo}\t{hi}\t.\t{strand}\t.\tgene_id "{gid}.1"; tag "{tag}";\n')
    cols = ["chrom", "enhancer_mid", "gene_symbol", "gene_id", "tss", "distance", "significant"]
    rows = [["chr1", 1100, "GA", "ENSG00000000001", 5000, 3900, 1],
            ["chr1", 9100, "GB", "ENSG00000000002", 7000, 2100, 0],
            ["chr2", 200, "GC", "ENSG00000000003", 600, 400, 0]]

    def table(name, keep=cols, symbols=False):
        """The table with the columns in keep; symbols: the gene_id column holds the gene symbols."""
        body = [r[:3] + [r[2]] + r[4:] if symbols else r for r in rows]
        return write_gz(os.path.join(tmp, name), ["\t".join(c for c in cols if c in keep)] + [
            "\t".join(str(v) for c, v in zip(cols, r) if c in keep) for r in body])

    out = os.path.join(tmp, "mane", "new", "t.maneTSS.hg38.tsv.gz")
    code, _ = run(M.main, ["--gtf", gtf, "--src", table("t.hg38.tsv.gz"), "--out", out])
    got = None
    if code == 0:
        with gzip.open(out, "rt") as fh:
            got = [(r["tss"], r["tss_source"], r["distance"], r["tss_screen"])
                   for r in csv.DictReader(fh, delimiter="\t")]
    check("build_screen_mane_table.py: MANE Select, else Ensembl canonical, else the screen's TSS; another chromosome "
          "never matches", got == [("5600", "MANE_Select", "4500", "5000"),
                                   ("7100", "Ensembl_canonical", "2000", "7000"), ("600", "screen", "400", "600")])
    code, msg = run(M.main, ["--gtf", gtf, "--src", table("t.hg38.tsv.gz"), "--check", "--out", out])
    check("build_screen_mane_table.py --check matches the file it wrote", code == 0 and "identical" in msg)
    sym = os.path.join(tmp, "sym.maneTSS.hg38.tsv.gz")
    code, msg = run(M.main, ["--gtf", gtf, "--src", table("sym.hg38.tsv.gz", symbols=True), "--out", sym])
    check("build_screen_mane_table.py: a table keyed on symbols is refused, nothing written",
          code == 1 and "unversioned Ensembl gene ids" in msg and not os.path.exists(sym))
    code, msg = run(M.main, ["--gtf", os.path.join(tmp, "absent.gtf"), "--src",
                             table("nosig.hg38.tsv.gz", keep=cols[:-1]), "--out", sym])
    check("build_screen_mane_table.py: a table without significant is refused before the GTF is read",
          code == 1 and "significant" in msg)


def test_pieces(tmp):
    import tss_piece_anchors as A
    import tss_piece_cache as C
    k, n = (os.path.join(CONFIGS, f"{s}-t1-enf-cage-mane.yaml") for s in ("gschwind", "green"))
    base = ["--cache-dir", tmp, "--k562-config", k, "--nha-config", n]
    for argv, says in ((["--source", "measured", "--check"], "--measured goes with"),
                       (["--source", "predicted", "--measured", "m.tsv.gz", "--check"], "--measured goes with"),
                       (["--source", "predicted"], "give --out-dir or --check")):
        code, msg = run(A.main, base + argv)
        check(f"tss_piece_anchors.py {' '.join(argv)}: refused", code == 2 and says in msg)
    shard = os.path.join(tmp, "cache", "new", "shard0.tsv")
    code, _ = run(C.main, ["--k562-config", k, "--nha-config", n, "--spans-only", "--shard", "0/400", "--out", shard])
    ok = code == 0 and os.path.exists(shard)
    if ok:
        with open(shard) as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        with open(shard[:-4] + ".manifest.json") as fh:
            man = json.load(fh)
        ok = man["spans_only"] and man["rows"] == len(rows) > 0 and all(r["k562_span"] for r in rows)
    check("tss_piece_cache.py --spans-only writes its shard and manifest into a new folder", ok)

    import tss_piece_lib as P
    import tss_piece_measured as Me
    ctss = os.path.join(tmp, "ctss")
    os.makedirs(ctss)
    for lib in (lib for libs in P.GROUPS.values() for lib in libs):   # one tag each: only the folder is checked
        write_gz(os.path.join(ctss, f"{lib}.hg38.ctss.bed.gz"), ["chr1\t100\t101\t.\t1\t+"])
    meas = [os.path.join(tmp, "meas", d, f"{d}.tsv.gz") for d in ("new", "again")]
    codes = [run(Me.main, ["--cache-dir", os.path.dirname(shard), "--ctss-dir", ctss, "--out", m])[0] for m in meas]
    same = codes == [0, 0] and all(os.path.exists(m) for m in meas)
    if same:            # the anchors record the table's sha256, so its gzip header holds no file name or time
        with open(meas[0], "rb") as a, open(meas[1], "rb") as b:
            same = a.read() == b.read()
    check("tss_piece_measured.py writes its table into a new folder, the same bytes under another name", same)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        test_strands()
        test_tables(tmp)
        test_tss_sets(tmp)
        test_mane(tmp)
        test_pieces(tmp)
    print(f"{'FAILED: ' + str(len(FAILS)) if FAILS else 'OK'}: builders")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
