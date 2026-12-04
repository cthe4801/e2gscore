"""Genes by symbol, everyday name, or Ensembl ID (GENCODE release 50). scripts/build_gene_table.py builds the tables."""
from __future__ import annotations

import difflib
import gzip
import os
import re
from functools import lru_cache
from typing import Dict, List, NamedTuple, Tuple

RELEASE = "v50"
#: Ensembl IDs that the release replaced, from the engine's list (score_eg.GENE_ID_ALIASES)
REPLACED = {"ENSG00000148362": "ENSG00000310560", "ENSG00000249069": "ENSG00000293676"}
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


class Gene(NamedTuple):
    id: str                             # ENSG..., without a version
    name: str
    chrom: str
    strand: str
    tss: int                            # start of the MANE Select transcript (Ensembl canonical where there is none)
    kind: str                           # protein_coding, lncRNA, ...
    starts: Tuple[int, ...]             # every transcript's start
    exons: Tuple[Tuple[int, int], ...]  # merged exons, 0-based, half-open


@lru_cache(maxsize=None)
def _index() -> Tuple[Dict[str, str], Dict[str, List[str]], Dict[str, List[str]]]:
    """{gene ID: its line}, {symbol: gene IDs} and {former symbol or everyday name: gene IDs}, names in capitals. A
    line is parsed only when its gene is asked for."""
    lines, symbols, aliases = {}, {}, {}
    with gzip.open(os.path.join(DATA, "genes.tsv.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            gene_id, name, _ = line.split("\t", 2)
            lines[gene_id] = line
            symbols.setdefault(name.upper(), []).append(gene_id)
    with gzip.open(os.path.join(DATA, "gene_aliases.tsv.gz"), "rt", encoding="utf-8") as fh:
        for line in fh:
            name, ids = line.rstrip("\n").split("\t")
            aliases[name] = ids.split(",")
    return lines, symbols, aliases


def _parse(line: str) -> Gene:
    gene_id, name, chrom, strand, tss, kind, starts, exons = line.rstrip("\n").split("\t")
    return Gene(gene_id, name, chrom, strand, int(tss), kind, tuple(map(int, starts.split(","))),
                tuple(tuple(map(int, e.split("-"))) for e in exons.split(",") if e))


def find(gene: str) -> Gene:
    """The gene with this name: its symbol (MYC), a former symbol or everyday name (p53), or its Ensembl ID. Where two
    genes share a symbol, the protein-coding one, then the one with more transcripts."""
    lines, symbols, aliases = _index()
    key = str(gene).strip().upper()
    stem = key.split(".")[0]
    if REPLACED.get(stem, stem) in lines:
        return _parse(lines[REPLACED.get(stem, stem)])
    plain = re.sub(r"[\s._-]", "", key)
    hits = [_parse(lines[i]) for i in symbols.get(key) or symbols.get(plain) or ()]
    if hits:
        return max(hits, key=lambda g: (g.kind == "protein_coding", len(g.starts)))
    hits = [_parse(lines[i]) for i in aliases.get(key) or aliases.get(plain) or ()]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise ValueError(f"{gene!r} is another name of {len(hits)} genes: {', '.join(g.name for g in hits)}. "
                         "Use one of these")
    near = difflib.get_close_matches(key, symbols, n=3)
    raise ValueError(f"no gene named {gene!r} in GENCODE {RELEASE}"
                     + (f". Did you mean {' or '.join(_parse(lines[symbols[n][0]]).name for n in near)}?" if near else
                        ". Try its current symbol (genenames.org) or its Ensembl ID"))


@lru_cache(maxsize=None)
def _coding(chrom: str) -> List[Tuple[int, int, Gene]]:
    """The protein-coding genes of a chromosome that have a symbol, with where each begins and ends."""
    here = [_parse(line) for line in _index()[0].values()
            if line.split("\t", 3)[2] == chrom and "\tprotein_coding\t" in line and "\tENSG" not in line]
    return [(min(g.starts + tuple(a for a, _ in g.exons)), max(g.starts + tuple(b for _, b in g.exons)), g) for g in here]


def at(chrom: str, start: int, end: int, besides: Gene) -> str:
    """What a place is in another protein-coding gene: 'promoter of HBG2', 'exon of HBB', or ''."""
    from .enhancers import PROMOTER, in_gene
    parts = {in_gene(g, start, end): g.name for a, b, g in _coding(chrom)
             if g.id != besides.id and start < b + PROMOTER and end > a - PROMOTER}
    return next((f"{part} of {parts[part]}" for part in ("promoter", "exon") if part in parts), "")
