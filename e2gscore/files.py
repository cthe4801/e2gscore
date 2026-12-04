"""Writing a table of scores to a file, also for a genome browser."""
from __future__ import annotations

from . import genes


def save(table, path) -> None:
    """Write a table from score() to a file. The name's ending says how:

    links.bedpe     arcs from each enhancer to its gene's start, for IGV
    links.bed       the enhancers, for any genome browser
    MYC.bedgraph    the scores along the genome, for any genome browser: for a profile()
    links.csv       the table, with commas; links.xlsx: for Excel; any other ending: with tabs"""
    kind = str(path).lower().rsplit(".", 1)[-1]
    if kind == "bedgraph":
        table = table[["chrom", "start", "end", "score"]].dropna().sort_values(["chrom", "start"])
        return table.to_csv(path, sep="\t", index=False, header=False)
    if kind in ("bed", "bedpe"):
        table = table[table["score"].notna()]
        strongest = table["score"].max() if len(table) else 1
        with open(path, "w", encoding="utf-8") as fh:
            for r in table.itertuples():
                name, start = f"{r.gene}:{r.cell_type}:{r.score:.3g}", genes.find(r.gene).tss
                where = [r.chrom, r.start, r.end] + ([r.chrom, start - 1, start] if kind == "bedpe" else [])
                # browsers shade by a score of 0 to 1000
                print(*where, name, max(0, round(1000 * r.score / strongest)) if strongest > 0 else 0, ".",
                      *(["."] if kind == "bedpe" else []), sep="\t", file=fh)
    elif kind == "xlsx":
        try:
            table.to_excel(path, index=False)
        except ImportError:
            raise ValueError("to write Excel files, run pip install openpyxl; or save the table as .csv, which Excel opens too") from None
    else:
        table.to_csv(path, sep="," if kind == "csv" else "\t", index=False)
