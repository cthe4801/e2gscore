"""The human genome (hg38), fetched piece by piece.

`fasta()` gives the path of an indexed FASTA that any program can read. Nothing is in it at first: `fetch()` fills in
the stretches a run reads, from the UCSC Genome Browser, and they stay there. The file is sparse, so it takes only the
space of what was fetched. To score many genes, pass your own hg38 FASTA instead (fasta= in score()).
"""
from __future__ import annotations

import json
import os
import socket
import tempfile
import time
import urllib.error

from . import internet
from .home import home

#: hg38's chromosomes and their lengths
SIZES = {
    "chr1": 248956422, "chr2": 242193529, "chr3": 198295559, "chr4": 190214555, "chr5": 181538259, "chr6": 170805979,
    "chr7": 159345973, "chr8": 145138636, "chr9": 138394717, "chr10": 133797422, "chr11": 135086622, "chr12": 133275309,
    "chr13": 114364328, "chr14": 107043718, "chr15": 101991189, "chr16": 90338345, "chr17": 83257441, "chr18": 80373285,
    "chr19": 58617616, "chr20": 64444167, "chr21": 46709983, "chr22": 50818468, "chrX": 156040895, "chrY": 57227415,
    "chrM": 16569}
URL = "https://api.genome.ucsc.edu/getData/sequence?genome=hg38;chrom={};start={};end={}"
BLOCK = 1 << 16                 # the genome is fetched in whole blocks of 65,536 bp
PER_REQUEST = 32                # blocks in one request: 2 Mb


def _offsets():
    """{chromosome: where its first base is in the file}: each chromosome is a header line and one line of bases."""
    at, out = 0, {}
    for chrom, size in SIZES.items():
        at += len(chrom) + 2            # ">chr1\n"
        out[chrom] = at
        at += size + 1
    return out, at


def fasta() -> str:
    """The FASTA's path; the file and its index are created on the first call."""
    folder = os.path.join(home(), "hg38")
    if not os.path.exists(folder):
        with tempfile.TemporaryDirectory(dir=home()) as tmp:
            new = os.path.join(tmp, "hg38")
            os.mkdir(new)
            _create(os.path.join(new, "hg38.fa"))
            for _ in range(20):                 # a virus scanner may hold the new files for a moment
                try:
                    os.rename(new, folder)      # all of it at once: several runs may start together
                    break
                except OSError:
                    if os.path.exists(folder):  # another run was first
                        break
                    time.sleep(0.5)
            else:
                raise PermissionError(f"could not make the folder {folder}")
    return os.path.join(folder, "hg38.fa")


def _create(path: str) -> None:
    offsets, _ = _offsets()
    with open(path, "wb") as fh:
        _sparse(fh)
        for chrom, size in SIZES.items():
            fh.seek(offsets[chrom] - len(chrom) - 2)            # over a hole, which takes no disk space until it is written
            fh.write(f">{chrom}\n".encode())
            fh.seek(offsets[chrom] + size)
            fh.write(b"\n")
    with open(path + ".have", "wb") as fh:
        fh.truncate(sum(_blocks(s) for s in SIZES.values()))
    with open(path + ".fai", "w") as fh:
        fh.writelines(f"{c}\t{s}\t{offsets[c]}\t{s}\t{s + 1}\n" for c, s in SIZES.items())
    # readers rebuild an index older than its FASTA; this one never is
    os.utime(path + ".fai", (4102444800, 4102444800))


def _sparse(fh) -> None:
    """Windows fills a hole with zeros unless it is asked not to."""
    if os.name == "nt":
        import ctypes
        import msvcrt
        ctypes.windll.kernel32.DeviceIoControl(                             # FSCTL_SET_SPARSE
            ctypes.c_void_p(msvcrt.get_osfhandle(fh.fileno())), 0x900C4, None, 0, None, 0, ctypes.byref(ctypes.c_ulong()), None)


def _blocks(size: int) -> int:
    return -(-size // BLOCK)


def fetch(chrom: str, start: int, end: int) -> None:
    """Make sure that chrom:start-end (0-based, half-open; clipped to the chromosome) is in the FASTA."""
    if chrom not in SIZES:
        raise ValueError(f"{chrom!r} is not a chromosome of hg38 ({', '.join(list(SIZES)[:2])}, ..., chrM)")
    start, end = max(0, start), min(SIZES[chrom], end)
    if start >= end:
        return
    path, offsets = fasta(), _offsets()[0]
    first = sum(_blocks(s) for c, s in SIZES.items() if list(SIZES).index(c) < list(SIZES).index(chrom))
    lo, hi = start // BLOCK, _blocks(end)
    with open(path + ".have", "rb") as have:
        have.seek(first + lo)
        missing = [lo + i for i, x in enumerate(have.read(hi - lo)) if not x]
    if not missing:
        return
    if not os.access(path, os.W_OK):
        raise ValueError(f"the DNA around this gene is not in {path} yet, and that file belongs to someone else. Pass your own genome "
                         "(fasta='hg38.fa'), or set E2GSCORE_HOME to a folder of your own")
    with open(path + ".have", "r+b") as have, open(path, "r+b") as fa:
        while missing:
            run = [missing.pop(0)]
            while missing and missing[0] == run[-1] + 1 and len(run) < PER_REQUEST:
                run.append(missing.pop(0))
            a, b = run[0] * BLOCK, min((run[-1] + 1) * BLOCK, SIZES[chrom])
            fa.seek(offsets[chrom] + a)
            fa.write(_download(chrom, a, b))
            fa.flush()
            os.fsync(fa.fileno())               # on the disk before it counts as there
            have.seek(first + run[0])
            have.write(b"\1" * len(run))
            have.flush()


def _download(chrom: str, start: int, end: int) -> bytes:
    url, wait = URL.format(chrom, start, end), 2
    while True:
        try:
            with internet.get(url, 30) as reply:
                dna = json.load(reply)["dna"]
            if len(dna) != end - start:
                raise ValueError(f"asked for {end - start} bases, got {len(dna)}")
            return dna.encode("ascii")
        except (urllib.error.URLError, ValueError, KeyError, OSError) as exc:
            if wait > 30 or isinstance(getattr(exc, "reason", None), socket.timeout):     # not even a refusal: a cluster's firewall
                raise ValueError(f"could not fetch {chrom}:{start}-{end} from the UCSC Genome Browser ({exc}). With no "
                                   "internet connection, pass your own genome: fasta='hg38.fa'") from exc
            time.sleep(wait)
            wait *= 4
