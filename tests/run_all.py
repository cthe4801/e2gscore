#!/usr/bin/env python3
"""Run every CPU test this environment can run, and summarise.

    python3 tests/run_all.py              # score.py --self-test and every tests/test_*.py
    python3 tests/run_all.py map frame    # only the tests whose names contain 'map' or 'frame'

Each test runs in its own process with this interpreter, from the repository root, one at a time: one line per
test, then 'N passed, M skipped, K failed', and exit status 1 if any failed. tests/weights/ is never run (its
checks load real model weights).

A test that stops because this environment lacks something optional is skipped, with the reason:
  * a package only some environments install (OPTIONAL): it ends on ModuleNotFoundError for that package;
  * model weights: it ends on `SystemExit("set NAME: <what is needed>")` and the variable NAME is unset.
Any other non-zero exit fails, and so does a stop after a printed failed check ('[FAIL] ...', 'FAIL ...').
"""
import argparse
import importlib.util
import os
import platform
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

#: Packages that only some environments install. A missing module of any other name fails the test, so a stale
#: import of this repository's own code cannot pass as a skip; add a new environment's packages here.
OPTIONAL = {"alphagenome", "alphagenome_pytorch", "baskerville", "borzoi_pytorch", "einops", "enformer_pytorch",
            "h5py", "huggingface_hub", "mamba_ssm", "pandas", "pyarrow", "pyfaidx", "safetensors", "scipy",
            "sklearn", "torch", "transformers", "triton", "zarr"}
MISSING = re.compile(r"ModuleNotFoundError: No module named '([\w.]+)'")
NO_WEIGHTS = re.compile(r"set ([A-Z][A-Z0-9_]*)\b")
FAILED_CHECK = re.compile(r"^\s*\[?FAIL", re.M)        # '[FAIL] ...', 'FAIL  ...', 'FAILED: ...'


def verdict(code, out):
    """PASS, SKIP or FAIL, and the line that says why."""
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    last = lines[-1] if lines else "(no output)"
    if code == 0:
        return "PASS", last
    if not FAILED_CHECK.search(out):
        m = MISSING.match(last)
        if m:
            pkg = m.group(1).split(".")[0]
            if pkg in OPTIONAL and importlib.util.find_spec(pkg) is None:
                return "SKIP", f"needs {pkg}"
        m = NO_WEIGHTS.match(last)
        if m and not os.environ.get(m.group(1)):
            return "SKIP", last
    return "FAIL", f"exit {code}: {last}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="run only the tests whose names contain one of these")
    names = ap.parse_args().names
    tests = [("score.py --self-test", ["score.py", "--self-test"])]
    tests += [(f[:-3], [os.path.join("tests", f)]) for f in sorted(os.listdir(HERE))
              if f.startswith("test_") and f.endswith(".py")]
    tests = [t for t in tests if not names or any(n in t[0] for n in names)]
    if not tests:
        ap.error(f"no test name contains {' or '.join(names)}")
    print(f"{sys.executable} (Python {platform.python_version()})")
    width = max(len(name) for name, _ in tests)
    counts = {"PASS": 0, "SKIP": 0, "FAIL": 0}
    for name, args in tests:
        print(f"{name:<{width}}  ", end="", flush=True)
        t = time.monotonic()
        # -u keeps stdout and stderr in order, so the last line is the one the test ended on
        p = subprocess.run([sys.executable, "-B", "-u"] + args, cwd=ROOT, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True, errors="replace")
        status, why = verdict(p.returncode, p.stdout)
        counts[status] += 1
        print(f"{status}  {time.monotonic() - t:5.0f} s  {why[:110]}", flush=True)
        if status == "FAIL":
            for line in p.stdout.splitlines()[-20:]:
                print("    | " + line)
    print(f"{counts['PASS']} passed, {counts['SKIP']} skipped, {counts['FAIL']} failed")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
