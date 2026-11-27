#!/usr/bin/env python3
"""builder_lib.py -- --check and --out of the input builders (build_gschwind_full_table.py, build_green_table.py,
build_screen_*.py, build_genome_tss_sets.py, build_v50_canonical_tss.py) and tss_piece_anchors.py. Standard library
only, so the base-environment builders can import it.

--check rebuilds a file in memory and compares it with the shipped one (or with --out): it writes nothing and exits 1 on
any difference. --out writes the file, creating its folder. Without --out nothing is written, so a shipped file is never
overwritten by default. A table is gzipped with no file name or time in its header, so a rebuild gives the same bytes.
"""
import gzip
import os


def add_args(ap, default):
    """--out and --check; default says what --check compares with when --out is not given."""
    ap.add_argument("--out", help=f"the file to write (with --check: to compare with; default {default})")
    ap.add_argument("--check", action="store_true", help="rebuild and compare; write nothing")


def check_args(ap, a, gz=True):
    if not (a.check or a.out):
        ap.error("give --out (a shipped file is never overwritten by default) or --check")
    if gz and a.out and not a.out.endswith(".gz"):
        ap.error("--out must end in .gz: the tables ship gzipped")


def check_or_write(data: bytes, out, check, shipped, note="", gz=True) -> int:
    """Under --check, compare data with the content of out (else of shipped) and print the verdict; else write data to
    out. note is printed with either. Returns the exit status: 1 if --check finds a difference, else 0."""
    if check:
        path = out or shipped
        if not os.path.exists(path):
            raise SystemExit(f"--check: {path} does not exist")
        with (gzip.open if gz else open)(path, "rb") as fh:
            same = fh.read() == data
        print(f"--check {path}: {note + '; ' if note else ''}{'identical' if same else 'DIFFERS'}")
        return 0 if same else 1
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + ".part", "wb") as fh:
        if gz:
            with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as z:
                z.write(data)
        else:
            fh.write(data)
    os.replace(out + ".part", out)      # a run stopped mid-write leaves no partial file under the real name
    print(f"wrote {out}{': ' + note if note else ''}")
    return 0
