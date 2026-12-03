"""score.py, the entry point: shipped configs resolve as released, --addon loads a user's add-on, the fast paths install
when named and only they read their settings, and refusals are one line.

Run with:

    python3 tests/test_launcher.py

Needs only numpy and PyYAML, like `score.py --self-test`, and takes seconds. Every check runs score.py as a user does,
in a new process, so an add-on loaded by one check cannot reach the next.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKBONE = "configs/unified-t1-backbone-enformer.yaml"

#: sha256 of the canonical JSON of the 43 resolved settings (`config` in --print-config) of shipped ledger rows, as
#: released. The launcher may add choices; what a shipped config resolves to never moves.
RELEASED = [
    (BACKBONE, ["anchor=single-tss"],                               # the engine alone, with an override
     "6ed65076721f56ef49daa20c41db49bd13b5010cb6a38d7f21599d0461523cb4"),
    ("configs/preprint/green-t1-ntv3-gm-alltss-all.yaml", [],       # a model, the astrocyte screen and tracks,
     "da28e312bf2690d6a04843d9352226c6cbea8194fca7e70230646c5d2b6c90cc"),  # readout_tss_set
    ("configs/preprint/green-ism-cbr-st-cage-mane.yaml", [],        # Cerberus's eight folds, a screen at the MANE TSS
     "e9499e722200dccfcac507e09e9a2dc73f8cf49603e5f16e57b57836802b5b4f"),
    ("configs/preprint/green-t1-flz-rna.yaml", [],                  # Flashzoi on Borzoi's track sets
     "ed47d94497df9471e04cbe2a4014967fdc241e0d364193923ad3b008000ae450"),
]
MODELS = ("enformer", "borzoi", "alphagenome", "flashzoi", "cerberus", "ntv3")
SCREENS = ("fulco2019", "gasperini2019", "flowfish-plus", "gschwind", "green",
           "gschwind-mane", "green-mane", "gschwind-5p", "green-refseq")

#: A user's add-on, kept outside the repository: one screen and one setting, registered as the built-in add-ons are.
TOY_ADDON = '''\
import registry as R
import score_eg as S

R.register_screen("toy-screen", "inputs/toy-screen.hg38.tsv")
R.add_param("toy_setting", S.Param(("off", "on"), "off", note="read by the add-on that adds it"))
R.on_backend(lambda b: setattr(b, "provenance", lambda: {"toy_weights": "toy.pt"}))   # a backend's own record
'''

FAILS = []


def check(name, cond, detail=""):
    print(("ok    " if cond else "FAIL  ") + name + (f"\n      {detail.strip()[-400:]}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def score(*args, addon_dir=None, environ=None):
    """score.py `args` in a new process: (exit status, stdout, stderr). Isolated (-I), so no user site directory or
    PYTHONPATH reaches it, unless a user's add-on directory has to be on PYTHONPATH, which -I ignores; `environ` adds
    environment variables."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", **(environ or {}))
    flags = ["-I"]
    if addon_dir:
        flags, env["PYTHONPATH"] = ["-s"], addon_dir
    p = subprocess.run([sys.executable, "-B", *flags, "score.py", *args], cwd=ROOT, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace")
    return p.returncode, p.stdout, p.stderr


def settings(*args, addon_dir=None, environ=None):
    """The `config` object --print-config prints (None if score.py refused), and stderr."""
    rc, out, err = score(*args, "--print-config", addon_dir=addon_dir, environ=environ)
    return (json.loads(out)["config"] if rc == 0 else None), err


def one_line_error(rc, err, *words):
    """A refusal is one line on stderr, `error: ...` naming each of `words`, and exit status 1: no traceback."""
    line = err.strip()
    return rc == 1 and "\n" not in line and line.startswith("error: ") and all(w in line for w in words)


def test_released_configs():
    for cfg, sets, want in RELEASED:
        got, err = settings("--config", cfg, *[a for s in sets for a in ("--set", s)])
        digest = got and hashlib.sha256(json.dumps(got, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        check(f"--print-config {' '.join([cfg] + sets)}: the released settings", digest == want, err)


def test_user_addon(tmp):
    with open(os.path.join(tmp, "toy_addon.py"), "w") as fh:
        fh.write(TOY_ADDON)
    run = ("--config", BACKBONE, "--set", "screen=toy-screen", "--set", "toy_setting=on")

    rc, _, err = score(*run, "--print-config", addon_dir=tmp)
    check("without --addon the setting does not exist: one line, no traceback",
          one_line_error(rc, err, "toy_setting"), err)

    got, err = settings(*run, "--addon", "toy_addon", addon_dir=tmp)
    check("--addon registers a new screen and a new setting",
          got is not None and (got["screen"], got["toy_setting"]) == ("toy-screen", "on"), err)
    base, _ = settings("--config", BACKBONE)
    others = {k: v for k, v in (got or {}).items() if k not in ("screen", "toy_setting")}
    check("... and leaves every other setting as it was", base is not None and others == {
        k: v for k, v in base.items() if k != "screen"})

    rc, out, err = score("--addon", "toy_addon", "--help", addon_dir=tmp)
    words = MODELS + SCREENS + ("toy-screen", "--addon MODULE", "--full-ism", "--lean-alphagenome")
    check("--help lists the models, the screens (the add-on's too), --addon and the fast paths",
          rc == 0 and all(w in out for w in words), err)

    manifest = os.path.join(tmp, "toy.json")
    rc, _, err = score(*run, "--addon", "toy_addon", "--addon", "toy_addon", "--addon", "astrocytes",
                       "--backend", "synthetic", "--manifest", manifest, addon_dir=tmp)
    recorded = None
    if rc == 0:
        with open(manifest) as fh:
            runtime = json.load(fh)["runtime"]
        recorded = (runtime.get("addons"), runtime.get("toy_weights"))
    check("a run lists the user's add-on, once, in its manifest as runtime.addons, beside the backend's own record",
          recorded == (["toy_addon"], "toy.pt"), err)


def test_builtin_addon_again_is_a_noop(tmp):
    outputs = []
    # a model add-on run twice registers a second builder, which the registry refuses, and a readout wrapper run
    # twice wraps itself; addons.<name> is the same file under another module name
    again = ["astrocytes", "flashzoi_register", "readout_tss_set", "addons.flashzoi_register", "addons.readout_tss_set"]
    for i, extra in enumerate(([], [a for m in again for a in ("--addon", m)])):
        tsv, manifest = os.path.join(tmp, f"run{i}.tsv"), os.path.join(tmp, f"run{i}.json")
        rc, _, err = score("--config", BACKBONE, *extra, "--backend", "synthetic", "--out", tsv,
                           "--manifest", manifest)
        check(f"synthetic run {' '.join(extra) or 'without --addon'}", rc == 0, err)
        if rc == 0:
            with open(tsv, "rb") as a, open(manifest, "rb") as b:
                outputs.append((a.read(), b.read()))
    check("naming built-in add-ons again changes neither the score table nor the manifest",
          len(outputs) == 2 and outputs[0] == outputs[1])
    check("... and a run without a user's add-on records no runtime.addons",
          bool(outputs) and "addons" not in json.loads(outputs[0][1])["runtime"])


def test_errors_are_one_line():
    # each misses another way: no such module or package, a file name (astrocytes is no package), not a module name
    for name in ("no_such_addon", "no_such_pkg.screens", "astrocytes.py", "addons/astrocytes.py", ".astrocytes"):
        rc, _, err = score("--config", BACKBONE, "--addon", name, "--print-config")
        check(f"--addon {name}: one line", one_line_error(rc, err, "--addon", name), err)
    rc, _, err = score("--config", BACKBONE, "--print-config", "--addon")
    check("--addon without a module name: one line", one_line_error(rc, err, "--addon"), err)
    rc, _, err = score("--config", BACKBONE, "--set", "cell_type=k526", "--print-config")
    check("a refused setting: one line", one_line_error(rc, err, "cell_type", "k526"), err)


def test_missing_dependency_is_named(tmp):
    os.makedirs(os.path.join(tmp, "labpkg"))
    with open(os.path.join(tmp, "labpkg", "__init__.py"), "w") as fh:
        fh.write("import a_package_this_env_lacks\n")
    open(os.path.join(tmp, "labpkg", "screens.py"), "w").close()
    rc, _, err = score("--config", BACKBONE, "--addon", "labpkg.screens", "--print-config", addon_dir=tmp)
    check("--addon names the module an add-on's package lacks, not the add-on",
          rc == 1 and "a_package_this_env_lacks" in (err.strip().splitlines() or [""])[-1], err)


def test_fast_path_settings():
    # a decoder halo below the decoder's receptive field: the lean path refuses it, and only the lean path reads it
    halo = {"SCORE_EG_AG_LEAN_DEC_HALO": "700"}
    got, err = settings("--config", BACKBONE, environ=halo)
    check("a lean-gradient size the lean path refuses leaves a run without --lean-alphagenome alone",
          got is not None, err)
    rc, _, err = score("--config", BACKBONE, "--lean-alphagenome", "--print-config", environ=halo)
    check("... and stops --lean-alphagenome in one line naming it",
          one_line_error(rc, err, "SCORE_EG_AG_LEAN_DEC_HALO"), err)


def test_own_options():
    full, err = settings("--config", BACKBONE)
    short, _ = settings("--c", BACKBONE)
    check("--c abbreviates score_eg.py's --config, not one of score.py's options",
          full is not None and short == full, err)

    def fast_paths(*options):
        """[exit status, whether ISM is cached, the module of AlphaGenome's registered builder] after score.main."""
        probe = ("import sys; sys.path.insert(0, '.'); import score, score_eg as S, registry as R; "
                 f"rc = score.main(['--config', '{BACKBONE}', '--print-config'] + {list(options)!r}); "
                 "print(rc, getattr(S._ism_map_in_frame, '_ism_fast', False), "
                 "getattr(R.BUILDERS.get('alphagenome'), '__module__', None), file=sys.stderr)")
        p = subprocess.run([sys.executable, "-B", "-I", "-c", probe], cwd=ROOT, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, encoding="utf-8", errors="replace")
        return p.stderr.split()[-3:], p.stderr

    got, err = fast_paths()
    check("ISM is cached unless --full-ism says otherwise", got == ["0", "True", "None"], err)
    got, err = fast_paths("--cached-ism", "--lean-alphagenome")
    check("--cached-ism, now the default, is still accepted; --lean-alphagenome installs its path",
          got == ["0", "True", "backend_alphagenome_lean"], err)
    got, err = fast_paths("--full-ism")
    check("--full-ism leaves the engine's own loop", got == ["0", "False", "None"], err)
    rc, _, err = score("--config", BACKBONE, "--full-ism", "--cached-ism", "--print-config")
    check("--full-ism with --cached-ism: refused in one line", one_line_error(rc, err, "--cached-ism"), err)


def _main():
    with tempfile.TemporaryDirectory(prefix="test_launcher_") as tmp:
        test_released_configs()
        test_user_addon(tmp)
        test_builtin_addon_again_is_a_noop(tmp)
        test_errors_are_one_line()
        test_missing_dependency_is_named(tmp)
        test_fast_path_settings()
        test_own_options()
    print(f"FAIL: {len(FAILS)} checks" if FAILS else "OK: launcher")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(_main())
