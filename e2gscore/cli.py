"""The command line: e2gscore score MYC --cell-type K562 --model borzoi"""
from __future__ import annotations

import argparse
import os
import sys

from . import __version__, cell_types, install, models, predict_links, profile, save, score, tracks


def _value(text):
    """A setting's value as Python: 200, 0.5, true, null, or the text itself."""
    import yaml
    return yaml.safe_load(text)


def _parser():
    ap = argparse.ArgumentParser(prog="e2gscore", description="Which enhancers control a gene, according to a model.")
    ap.add_argument("--version", action="version", version=f"e2gscore {__version__}")
    sub = ap.add_subparsers(dest="command", metavar="COMMAND", required=True)

    for name, about in (("score", "score enhancers for a gene"), ("predict-links", "find a gene's enhancers"),
                        ("profile", "score all the DNA around a gene")):
        s = sub.add_parser(name, help=about, description=f"{about[0].upper()}{about[1:]}. The table goes to the screen, or to --out.")
        s.add_argument("gene", nargs="*" if name == "score" else "+",
                       help="one or more genes" + ("; none when --enhancers has a gene column" if name == "score" else ""))
        s.add_argument("-c", "--cell-type", action="append", metavar="NAME", help='"liver", "CD8 T cell"; can be repeated')
        s.add_argument("-m", "--model", default="flashzoi", help="see: e2gscore models; by default, flashzoi")
        s.add_argument("-o", "--out", metavar="FILE", help="write the table here; .bedpe, .bed or .bedgraph for a genome browser")
        s.add_argument("--readout", help='"RNA-seq", "CAGE", ... (by default, the best one the model has)')
        s.add_argument("--tracks", nargs="+", metavar="TRACK", help="the model's own tracks; see: e2gscore tracks")
        s.add_argument("--weights", nargs="+", type=int, metavar="N", help="which of the model's trained copies to use, such as 3")
        s.add_argument("--fasta", help="your own hg38 genome")
        s.add_argument("--device", help="cuda or cpu")
        s.add_argument("--set", action="append", default=[], metavar="SETTING=VALUE", help="a setting of the engine")
        if name == "score":
            s.add_argument("-e", "--enhancers", metavar="FILE", required=True, help="BED file, table, or a region such as chr1:100-600")
            s.add_argument("--method", default="gradient", help="gradient, or ism (in silico mutagenesis)")
        if name == "profile":
            s.add_argument("--signed", action="store_true", help="say whether the DNA raises or lowers the gene's expression")
        else:
            s.add_argument("--cutoff", type=float, help="the score from which an enhancer counts as a link")
        if name == "predict-links":
            s.add_argument("--sliding", action="store_true", help="look every 128 bp instead of at ENCODE's candidate elements")
            s.add_argument("--include-gene", action="store_true", help="also find places in the gene's own promoters and exons")

    s = sub.add_parser("cell-types", help="the cell types and tissues you can name")
    s.add_argument("search", nargs="*", help="show those that match")
    s.add_argument("-m", "--model", help="show those one model has")
    s = sub.add_parser("tracks", help="a model's own tracks")
    s.add_argument("model")
    s.add_argument("cell_type", nargs="*")
    sub.add_parser("models", help="the models, and what each one needs")
    s = sub.add_parser("install", help="set a model up before its first use, such as on a cluster")
    s.add_argument("model", help="a model's name, or all")
    s.add_argument("--accept-terms", action="store_true", help="accept the model's terms of use")
    return ap


def _show(table, out=None):
    if out:
        save(table, out)
        print(f"{len(table)} rows written to {out}", file=sys.stderr)
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", newline="")                # on Windows too
        table.to_csv(sys.stdout, sep="\t", index=False, lineterminator="\n")


def main(argv=None):
    a = _parser().parse_args(argv)
    try:
        if a.command in ("score", "predict-links", "profile"):
            if a.out and not os.path.isdir(os.path.dirname(os.path.abspath(a.out))):
                sys.exit(f"e2gscore: there is no folder for {a.out}")            # before a long run
            more = {name: getattr(a, name) for name in ("readout", "tracks", "weights", "fasta", "device", "method", "cutoff", "include_gene", "signed", "sliding")
                    if hasattr(a, name)}
            more.update((name, _value(value)) for name, value in (x.split("=", 1) for x in a.set))
            _show(score(a.gene or None, a.cell_type, a.enhancers, a.model, **more) if a.command == "score" else
                  (predict_links if a.command == "predict-links" else profile)(a.gene, a.cell_type, a.model, **more), a.out)
        elif a.command == "cell-types":
            _show(cell_types(" ".join(a.search) or None, a.model))
        elif a.command == "tracks":
            _show(tracks(a.model, " ".join(a.cell_type) or None))
        elif a.command == "models":
            _show(models().reset_index())
        else:
            install(a.model, accept_terms=a.accept_terms)
    except (ValueError, RuntimeError) as exc:           # a wrong name or a missing model is a message, not a traceback
        sys.exit(f"e2gscore: {exc}")
    except BrokenPipeError:                             # e2gscore cell-types | head
        sys.stderr.close()


if __name__ == "__main__":
    main()
