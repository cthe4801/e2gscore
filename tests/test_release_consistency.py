#!/usr/bin/env python3
"""
tests/test_release_consistency.py -- the ledger, configs, score tables, manifests and model notices agree.

    python3 tests/test_release_consistency.py          # base environment (numpy, PyYAML); no model, no genome

Checks:
  - layout: every file sits in a folder of the release, and scripts/README.md indexes every script under scripts/
    (the check knows folders, not file names: which files a folder may hold is for review, not for this test);
  - ledger: one reproducing.tsv row per score table in scores/, and a manifest beside each table a config produced
    exactly when its note does not say it has none; every config and anchors file a row names exists, and every
    config is used;
  - uses: the "Used in:" of each config in configs/preprint/ names exactly the figures and tables that the labels of
    its rows (their preprint part) name, so a label and its config cannot drift apart;
  - recipes: each row's config and overrides resolve, as `score.py --print-config` resolves them, to the settings its
    manifest records; where the manifest records anything else, the row's note names it; a major-TSS run names its
    anchors file or its note says "without --anchors", which no other note says; a note names --cached-ism exactly
    when its manifest shows the cached ISM loop; and what a note says its manifest records ("no name",
    "this table's name", "no stats", "N of the M settings") is true;
  - columns: the run flag a note names (--free-mean-subtract, --free-grid or neither) writes the table's header, the
    note names exactly the column families (nu_*, score__*, score__rep) and the single columns ("<name> column") that
    differ from the recipe's, and every column a note names is in its table;
  - commands: every script a note names exists, takes every flag the note passes to it and gets every option it
    requires, and an ISM statistic's run keeps its draws (--ism-draws);
  - notices: NOTICE-AlphaGenome.md and NOTICE-NTv3.md list exactly the files computed from that model's outputs;
  - registrations: each registered model that tests/test_frame_guard.py does not probe passes the frame guard on the
    settings of the first ledger row that runs it, and the K562 and astrocyte screens load their registered pair counts
    (10,353 and 2,303) at the MANE Select TSS.
"""
import ast
import contextlib
import csv
import functools
import gzip
import io
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(ROOT, "addons"), ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import score_eg as S  # noqa: E402

ENGINE_PARAMS = list(S.PARAMS)          # the engine's own settings, before score.py's add-ons extend them
import score  # noqa: E402,F401  registers the add-ons, as a score.py run does

FIELDS = ["result", "config", "overrides", "anchors", "figures", "note", "paper"]
MARKERS = ("(derived)", "(baseline)", "(not an E2GScore run)")     # rows with no config of their own
#: Folders of the release. Code lives in these, so a new subfolder of scripts/ or e2gmap/ is a new component and
#: joins this list (and its README); data folders may grow freely.
FOLDERS = {".github", "addons", "configs", "data", "docs", "e2gmap", "e2gscore", "experts", "inputs", "licenses", "scores", "scripts",
           "tests"}
SUBFOLDERS = {"scripts": {"alphagenome2", "baselines"}, "e2gmap": {"configs"}}
NOTICES = {"alphagenome": "NOTICE-AlphaGenome.md", "ntv3": "NOTICE-NTv3.md"}
FAMILIES = ("score__rep", "nu_*", "score__*")    # how a note names a group of columns (family())
LABEL = re.compile(r"(Supplementary Figs?\.|Supplementary Tables?|Figs?\.) (.+)")      # one part of a figures label
#: The two screens' registered pair counts, each loaded through a config that scores it at the MANE Select TSS.
SCREEN_PAIRS = (("configs/preprint/gschwind-t1-ag-cage-mane.yaml", 10353),
                ("configs/preprint/green-t1-ag-cage-mane.yaml", 2303))
FAILS = []


def check(name, problems):
    """Print one check's verdict and up to five of its problems."""
    print(("ok    " if not problems else "FAIL  ") + name)
    for p in problems[:5]:
        print("      " + p)
    if len(problems) > 5:
        print(f"      ... and {len(problems) - 5} more")
    if problems:
        FAILS.append(name)


def path(rel):
    return os.path.join(ROOT, rel)


def header(rel):
    with gzip.open(path(rel), "rt", encoding="utf-8") as fh:
        return fh.readline().rstrip("\n").split("\t")


def manifest_of(result):
    rel = result.replace(".scores.tsv.gz", ".manifest.json")
    return rel if os.path.exists(path(rel)) else None


def tracked_files():
    """The files of the release: git's list in a clone, else the root's files and the release folders' files."""
    try:
        top = subprocess.run(["git", "-C", ROOT, "rev-parse", "--show-toplevel"], capture_output=True, check=True,
                             text=True).stdout.strip()
        if os.path.realpath(top) == os.path.realpath(ROOT):
            out = subprocess.run(["git", "-C", ROOT, "ls-files", "-z"], capture_output=True, check=True).stdout
            return [f for f in out.decode().split("\0") if f]
    except (OSError, subprocess.CalledProcessError):
        pass
    # a copy without git (an archive): the user's own folders beside the release (a venv/, an --out) are not its files
    out = [f for f in os.listdir(ROOT) if os.path.isfile(os.path.join(ROOT, f))]
    for top in sorted(FOLDERS & set(os.listdir(ROOT))):
        for dp, dn, fn in os.walk(os.path.join(ROOT, top)):
            dn[:] = [d for d in dn if not d.startswith(".") and d != "__pycache__"]
            out += [os.path.relpath(os.path.join(dp, f), ROOT).replace(os.sep, "/") for f in fn]
    return out


def resolve(row):
    """The settings and resolved protocol `score.py --config C --set ... --print-config` prints for a row."""
    theta = S.fill_defaults(S.apply_overrides(S.load_config(path(row["config"])), row["overrides"].split()))
    S.validate(theta)
    return theta, S.manifest(theta, S.resolve(theta), S.RunStats())


def grid_header(theta, flag):
    """The header a run of theta writes with `flag` (None, --free-grid or --free-mean-subtract)."""
    S.FREE_GRID, S.FREE_MEAN_SUBTRACT = (), False
    try:
        if flag:
            with contextlib.redirect_stderr(io.StringIO()):      # the grid lists its columns on stderr
                S._configure_free_grid(theta, flag == "--free-mean-subtract")
        return S._output_fields(False)
    finally:
        S.FREE_GRID, S.FREE_MEAN_SUBTRACT = (), False


def family(column):
    """The name a note uses for a column: score__rep<k> tables, nu_*, score__*, or the column itself."""
    if re.match(r"score__rep\d+$", column):
        return "score__rep"
    if column.startswith("nu_"):
        return "nu_*"
    if column.startswith("score__"):
        return "score__*"
    return column


@functools.lru_cache(maxsize=None)
def required_of(script):
    """The options a script's argparse marks required=True, sorted."""
    out = set()
    for node in ast.walk(ast.parse(open(path(script), encoding="utf-8").read())):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument" and node.args and \
                isinstance(node.args[0], ast.Constant) and str(node.args[0].value).startswith("--") and \
                any(k.arg == "required" and getattr(k.value, "value", False) is True for k in node.keywords):
            out.add(node.args[0].value)
    return sorted(out)


@functools.lru_cache(maxsize=None)
def flags_of(script):
    """Every option string a script's source defines (argparse arguments, or a launcher's own option tuple)."""
    found = set()
    for node in ast.walk(ast.parse(open(path(script), encoding="utf-8").read())):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and re.match(r"--[a-z]", node.value):
            found.add(node.value)
    return found


def layout(files):
    """Files outside the release's folders, and scripts scripts/README.md does not index."""
    bad = []
    for f in files:
        parts = f.split("/")
        if len(parts) > 1 and parts[0] not in FOLDERS:
            bad.append(f"{f}: {parts[0]}/ is not a folder of the release")
        elif len(parts) > 2 and parts[0] in SUBFOLDERS and parts[1] not in SUBFOLDERS[parts[0]]:
            bad.append(f"{f}: {parts[0]}/{parts[1]}/ is not a folder of the release")
    index = open(path("scripts/README.md"), encoding="utf-8").read()
    for f in files:
        if f.startswith("scripts/") and f.endswith(".py"):
            rel = f[len("scripts/"):]
            if not re.search(r"(?<![\w/.-])(?:scripts/)?" + re.escape(rel) + r"(?![\w.-])", index) and \
                    not ("/" in rel and rel.split("/")[0] + "/" in index):
                bad.append(f"{f} is not in scripts/README.md")
    return bad


def ledger(rows, files):
    """The ledger's shape, and its rows against the score tables, manifests, configs and anchors files."""
    bad = []
    with open(path("reproducing.tsv"), encoding="utf-8") as fh:
        if fh.readline().rstrip("\n").split("\t") != FIELDS:
            bad.append(f"the header is not {FIELDS}")
        bad += [f"line {i}: {len(ln.split(chr(9)))} fields" for i, ln in enumerate(fh, start=2)
                if len(ln.rstrip("\n").split("\t")) != len(FIELDS)]
    results = [r["result"] for r in rows]
    bad += [f"{r} has two rows" for r in sorted({r for r in results if results.count(r) > 1})]
    tables = sorted(f for f in files if f.startswith("scores/") and f.endswith(".scores.tsv.gz"))
    bad += [f"{t} has no row" for t in sorted(set(tables) - set(results))]
    bad += [f"{r} does not exist" for r in sorted(set(results) - set(tables))]
    for r in rows:
        if r["paper"] not in ("icbinb", "preprint", "both"):
            bad.append(f"{r['result']}: paper {r['paper']!r}")
        if r["config"] in MARKERS:
            if r["overrides"] or r["anchors"]:
                bad.append(f"{r['result']}: overrides or anchors without a config")
            continue
        if not (r["config"].startswith("configs/") and os.path.exists(path(r["config"]))):
            bad.append(f"{r['result']}: config {r['config']} does not exist")
        if r["anchors"] and not os.path.exists(path(r["anchors"])):
            bad.append(f"{r['result']}: anchors {r['anchors']} does not exist")
        if (manifest_of(r["result"]) is None) != ("has no manifest" in r["note"]):
            bad.append(f"{r['result']}: its note and its manifest disagree on whether it has one")
    manifests = [f for f in files if f.startswith("scores/") and f.endswith(".manifest.json")]
    bad += [f"{m} belongs to no table" for m in manifests
            if m.replace(".manifest.json", ".scores.tsv.gz") not in set(tables)]
    configs = sorted(f for f in files if f.startswith("configs/") and f.endswith(".yaml"))
    bad += [f"{c} is named by no row" for c in sorted(set(configs) - {r["config"] for r in rows})]
    return bad


def items(label):
    """The figures and tables a label names, one string each: 'Figs. 2–4' names Fig 2, Fig 3 and Fig 4."""
    out = set()
    for part in filter(None, (p.strip() for p in label.split(";"))):
        m = LABEL.fullmatch(part)
        if m is None:                                   # "Results (text)", "Methods (text)"
            out.add(part)
            continue
        kind = re.sub(r"s?\.?$", "", m.group(1))       # singular and plural name one kind
        for x in m.group(2).split(", "):
            lo, dash, hi = x.partition("–")
            out |= {f"{kind} {i}" for i in range(int(lo), int(hi) + 1)} if dash and lo.isdigit() and hi.isdigit() \
                else {f"{kind} {x}"}
    return out


def uses(rows):
    """Each preprint config's "Used in:" against the preprint labels of the rows it produces."""
    named = {}
    for r in rows:
        if r["config"].startswith("configs/preprint/"):
            label = "" if r["paper"] == "icbinb" else r["figures"].split(" | preprint: ")[-1]
            named.setdefault(r["config"], set()).update(items(label))
    bad = []
    for config, want in sorted(named.items()):
        said = items(S.load_config(path(config)).get("_comment", "").partition("Used in: ")[2].rstrip("."))
        if said != want:
            bad.append(f"{config}: its Used in: adds {sorted(said - want)} and lacks {sorted(want - said)}")
    return bad


def recipes(rows):
    """Each configured row's recipe against its manifest; also returns {result: resolved settings}."""
    bad, resolved = [], {}
    for r in rows:
        if r["config"] in MARKERS or not os.path.exists(path(r["config"])):
            continue
        try:
            theta, printed = resolve(r)
        except (S.ConfigError, KeyError, ValueError, TypeError) as e:
            bad.append(f"{r['result']}: {type(e).__name__}: {str(e).splitlines()[0]}")
            continue
        resolved[r["result"]] = theta
        mrel, note = manifest_of(r["result"]), r["note"]
        if (theta["tss_major"] and not r["anchors"]) != ("without --anchors" in note):
            bad.append(f"{r['result']}: its note and its anchors column disagree on whether it has an anchors file")
        if mrel is None:
            continue
        m = json.load(open(path(mrel), encoding="utf-8"))
        got = m.get("config", {})
        for k, v in got.items():
            if printed["config"].get(k) != v and \
                    not re.search(r"manifest records\b[^;]*\b" + re.escape(k) + r"\b", note):     # in the same clause
                bad.append(f"{r['result']}: {k} is {printed['config'].get(k)!r} by the recipe, {v!r} in its manifest")
        n_rec = sum(k in got for k in S.PARAMS)
        claim = re.search(r"manifest records \d+ of the \d+ settings", note)
        if any(k not in got for k in ENGINE_PARAMS) != bool(claim) or \
                (claim and claim.group(0) != f"manifest records {n_rec} of the {len(S.PARAMS)} settings"):
            bad.append(f"{r['result']}: its note miscounts its manifest's settings ({n_rec} of {len(S.PARAMS)})")
        bad += [f"{r['result']}: add-on setting {k} is not in its manifest and not at its default"
                for k in S.PARAMS if k not in ENGINE_PARAMS and k not in got and theta[k] != S.PARAMS[k].default]
        name, own = m.get("name"), theta.get("_name")
        stem = os.path.basename(r["result"])[:-len(".scores.tsv.gz")]
        said = None if "manifest records no name" in note else stem if "this table's name" in note else own
        if name != said:
            bad.append(f"{r['result']}: its manifest names {name!r}, its note or config {said!r}")
        ours = [o.lower() for o in r["overrides"].split()]
        theirs = [o.lower() for o in m.get("overrides", [])]
        bad += [f"{r['result']}: override {o} is not in its manifest" for o in r["overrides"].split()
                if o.lower() not in theirs and o not in note]
        bad += [f"{r['result']}: its manifest records override {o} the row lacks" for o in theirs if o not in ours]
        stats = m.get("stats")              # None where the manifest has no stats block, which needs no note
        if stats is not None and (stats == {}) != ("manifest records no stats" in note):
            bad.append(f"{r['result']}: its note and its manifest disagree on whether the manifest records stats")
        # A cached ISM run records ism_fast, but some shipped lean-AlphaGenome manifests lack it. The full loop calls
        # forward for every lesion, so an ISM run whose backend counted no forward pass took the cached loop.
        rt, st = m.get("runtime", {}), stats or {}
        cached = "ism_fast" in rt or \
            (theta["method"] == "ism" and rt.get("n_forward") == 0 and st.get("gpu_calls", 0) > 0)
        if cached != ("--cached-ism" in note):
            bad.append(f"{r['result']}: its manifest says the cached ISM path {'ran' if cached else 'did not run'}, "
                       f"its note {'does not name' if cached else 'names'} --cached-ism")
    return bad, resolved


def named(fam, note):
    """Whether a note names a column family: a family by its pattern, a single column as '<name> column'."""
    if fam in FAMILIES:
        return fam in note
    return re.search(r"\b" + re.escape(fam) + r" column\b", note) is not None


def columns(rows, resolved):
    """Each table's header against the columns its note's run flag writes, and every column a note names."""
    bad = []
    for r in rows:
        note, got = r["note"], header(r["result"])
        bad += [f"{r['result']}: its note names a column {c} the table does not have"
                for c in re.findall(r"\b(?:score__|nu_)[A-Za-z0-9_-]*[A-Za-z0-9]", note) if c not in got]
        theta = resolved.get(r["result"])
        if theta is None:
            continue
        run = note.split("; then:")[0]
        flag = "--free-mean-subtract" if "--free-mean-subtract" in run else "--free-grid" if "--free-grid" in run \
            else None
        if any(re.search(r"-ms[01]\b", c) for c in got if c.startswith("score__")) and flag != "--free-mean-subtract":
            bad.append(f"{r['result']}: score__*-ms<k> columns, but its note does not name --free-mean-subtract")
        try:
            want = grid_header(theta, flag)
        except S.ConfigError as e:
            bad.append(f"{r['result']}: {flag} is refused for this config: {str(e).splitlines()[0]}")
            continue
        diff = {family(c) for c in set(got) ^ set(want)}
        bad += [f"{r['result']}: {f} columns differ from the recipe's, and its note does not say so"
                for f in sorted(diff) if not named(f, note)]
        singles = sorted(c for c in set(got) | set(want) if family(c) == c)     # not the ledger's "anchors column"
        bad += [f"{r['result']}: its note says its {f} columns differ from the recipe's, but they do not"
                for f in FAMILIES + tuple(singles) if named(f, note) and f not in diff]
        if not diff and got != want:
            bad.append(f"{r['result']}: the columns are in another order than the recipe writes them")
    return bad


def commands(rows):
    """Every script and file a note names, and the flags it passes each script."""
    bad = []
    for r in rows:
        if re.search(r"scripts/ism_(strand_auto|statistic_tables)\.py", r["note"]) and "--ism-draws" not in r["note"]:
            bad.append(f"{r['result']}: an ISM statistic whose run does not keep its draws (--ism-draws)")
        for seg in r["note"].split(";"):
            script = "score.py"                     # a clause without a script ("run with --free-grid") is score.py's
            for tok in re.findall(r"[^\s'(),:]+", seg):
                if re.search(r"\.(py|sh)$", tok):
                    script = tok
                    if not os.path.exists(path(tok)):
                        bad.append(f"{r['result']}: {tok} does not exist")
                elif re.match(r"(configs|scores|data|inputs|docs)/\S+\.\w+$", tok) or tok.endswith(".md"):
                    if not os.path.exists(path(tok)):
                        bad.append(f"{r['result']}: {tok} does not exist")
                elif tok.startswith("--") and script.endswith(".py") and os.path.exists(path(script)):
                    if tok not in flags_of(script) | (flags_of("score_eg.py") if script == "score.py" else set()):
                        bad.append(f"{r['result']}: {script} has no option {tok}")
            cmds = list(re.finditer(r"python3 (\S+\.py)", seg))
            for i, c in enumerate(cmds):
                prog = c.group(1)
                args = seg[c.end():cmds[i + 1].start() if i + 1 < len(cmds) else len(seg)].split()
                if os.path.exists(path(prog)):
                    bad += [f"{r['result']}: {prog} requires {o}" for o in required_of(prog) if o not in args]
    return bad


def notices(rows, resolved):
    """The files each model notice lists against the files computed from that model."""
    bad = []
    stems = {os.path.basename(r)[:-len(".scores.tsv.gz")]: r for r in resolved}
    model_of = {res: theta["model"] for res, theta in resolved.items()}
    for r in rows:
        if r["config"] == "(derived)":                 # derived from the run its note names
            runs = {model_of[stems[s]] for s in re.findall(r"[\w.-]+", r["note"]) if s in stems}
            if len(runs) != 1:
                bad.append(f"{r['result']}: its note names no single run to derive from")
            model_of[r["result"]] = runs.pop() if len(runs) == 1 else None
        elif r["config"] == "(not an E2GScore run)" and "AlphaGenome" in r["note"]:
            model_of[r["result"]] = "alphagenome"      # AlphaGenome 2 through DeepMind's API
    for model, notice in NOTICES.items():
        want = set()
        for res, mod in model_of.items():
            if mod == model:
                want |= {res} | ({manifest_of(res)} - {None})
        want |= {r["anchors"] for r in rows if r["anchors"].startswith(f"data/anchors/{model}.pred.")}
        listed, beside = set(), set()
        for ln in open(path(notice), encoding="utf-8"):
            listed |= set(re.findall(r"^- `([^`]+)`", ln))
            if "the manifests beside the tables above" in ln:
                beside |= {m for m in map(manifest_of, [x for x in listed if x.endswith(".scores.tsv.gz")]) if m}
        listed |= beside
        bad += [f"{notice} does not list {f}" for f in sorted(want - listed)]
        bad += [f"{notice} lists {f}, which is not computed from {model}" for f in sorted(listed - want)]
    return bad


def registrations(resolved):
    """Every registered model's frame guard on a ledger row's settings, and each shipped screen's pair count."""
    bad = []
    # tests/test_frame_guard.py probes these three in depth; a probe costs seconds per model
    for model in sorted(set(S.MODEL_META) - {"enformer", "borzoi", "alphagenome"}):
        theta = next((t for t in resolved.values() if t["model"] == model), None)
        if theta is None:
            bad.append(f"{model}: no ledger row runs it")
            continue
        try:
            status = S.frame_selftest(S.MODEL_META[model], theta).get("status")
        except S.FrameError as e:
            status = str(e).splitlines()[0]
        if status != "passed":
            bad.append(f"{model}: frame guard {status}")
    for config, n in SCREEN_PAIRS:
        theta = S.fill_defaults(S.load_config(path(config)))
        S.validate(theta)
        with contextlib.redirect_stderr(io.StringIO()):
            got = len(S.load_screen(theta))
        if got != n:
            bad.append(f"{theta['screen']}: {got:,} pairs, not {n:,}")
    return bad


def main():
    rows = list(csv.DictReader(open(path("reproducing.tsv"), encoding="utf-8"), delimiter="\t"))
    files = tracked_files()
    check("every file sits in a folder of the release; scripts/README.md indexes every script", layout(files))
    check(f"{len(rows)} ledger rows: one per score table, a manifest or a reason, every config used",
          ledger(rows, files))
    check("each preprint config's Used in: names what its rows' labels name", uses(rows))
    bad, resolved = recipes(rows)
    check(f"{len(resolved)} recipes resolve to the settings their manifests record", bad)
    check("each table's columns are those its note's run flag writes, or the note says how they differ",
          columns(rows, resolved))
    check("every script a note names exists and takes the flags the note passes", commands(rows))
    check("NOTICE-AlphaGenome.md and NOTICE-NTv3.md list exactly the files computed from their model",
          notices(rows, resolved))
    check("every registered model passes the frame guard; each screen holds its pairs", registrations(resolved))
    print(f"{'FAILED: ' + ', '.join(FAILS) if FAILS else 'OK'}: release consistency")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
