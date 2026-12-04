"""score(), predict_links() and profile(): from a gene and a cell type to a table."""
from __future__ import annotations

import difflib
import os
import sys
from typing import Dict

from . import ccres, enhancers as E, explain, genes as G
from .celltypes import READOUT_NAMES
from .catalog import find as find_model
from .weights import label

#: the method weighs DNA by its distance from an enhancer's middle: beyond about 1,200 bp it hardly counts
WIDE = 2500
#: one row of a profile, in bp
BIN = 128
COLUMNS = ["gene", "cell_type", "chrom", "start", "end", "name", "type", "distance", "score", "confidence", "share", "predicted_link", "predicted_expr", "readout"]


def score(gene=None, cell_type=None, enhancers=None, model="flashzoi", *, readout=None, tracks=None, weights=None, method="gradient", cutoff=None,
          fasta=None, device=None, api_key=None, quiet=False, **settings):
    """Score how strongly enhancers control a gene in a cell type, according to a model. Returns a table.

        import e2gscore as e2g
        e2g.score("MYC", "K562", "chr8:127960391-127960502")                  # one enhancer
        e2g.score("MYC", "K562", "peaks.bed")                                 # a list of them
        e2g.score(enhancers="pairs.tsv", cell_type="K562")                    # pairs of enhancer and gene, for many genes

    gene        a symbol, everyday name or Ensembl ID, or a list of them. Leave it out when `enhancers` has a gene column:
                each enhancer is then scored for its own gene.
    cell_type   a name, or a list of names: "liver", "fetal liver", "CD8 T cell". e2g.cell_types() lists them.
    enhancers   a BED file, a table (a file or a DataFrame) with chrom, start and end, or regions like "chr1:100-600", in hg38.
                Of a list, the table has the enhancers within the model's reach of the gene; of a table with a gene column,
                it has every row, in order, with your other columns. To find a gene's enhancers instead, use e2g.predict_links().
    model       a name from e2g.models(), or a model of your own from e2g.wrap(). The first call that uses a model sets
                it up by itself. The default, Flashzoi, is free to use and runs on any computer.
    readout     what to read the gene's expression from: "RNA-seq" over its exons, "CAGE" at its main transcription start (MANE Select),
                "CAGE at every TSS", or another that e2g.models() lists. By default, the model's best one that the cell type has.
    tracks      the model's own tracks to read instead of a cell type's: numbers from e2g.tracks(model)
    weights     which of the model's trained copies to use: a number, or a list of them. Borzoi has replicates 0 to 3 (models()
                shows them all). By default, all of them averaged; one alone is noisier.
    method      "gradient", or "ism" (in silico mutagenesis: shuffle each enhancer's DNA; the score is the size of the log2 change in
                the gene's predicted expression; slower)
    cutoff      the score from which an enhancer counts as a link. By default, the model's score that finds 70% of the enhancers
                validated by CRISPRi in K562 cells.
    fasta       your own hg38 genome. By default, the DNA around each gene is fetched from the UCSC Genome Browser.
    device      "cuda" or "cpu"
    api_key     for AlphaGenome 2, unless the environment variable ALPHAGENOME_API_KEY holds it
    quiet       print nothing
    settings    any of the engine's settings, such as gaussian_sigma=200. e2g.help() lists them.

    The table has one row per gene and enhancer. `score` is how much the gene's predicted expression depends on the
    enhancer's DNA; compare scores only within one model and readout. It is empty for an enhancer further from the gene
    than the model can see. `predicted_link` is whether the score reaches the cutoff, and `confidence` how many
    times the cutoff it is: the higher, the more likely the link is real. `predicted_expr` is how strongly the model predicts the
    gene in that cell type: near 0, the gene is silent there, and its links mean nothing. `distance` is in bp, from the
    enhancer's middle to the gene's main transcription start.
    table.attrs["e2gscore"] holds the tracks, cutoffs and settings that were used."""
    if enhancers is None:
        raise ValueError("which enhancers? Pass a file, a table or a region such as 'chr1:100-600'. To find a gene's enhancers, use e2g.predict_links()")
    settings, m, listed = _checked(settings), find_model(model), E.read(enhancers)
    paired = gene is None and listed.paired                     # each enhancer with its own gene
    genes, per_gene = _pair(listed.elements) if paired else _genes(gene, listed, m.window)
    choices = m.choose(cell_type, readout, tracks)
    limits = [_cutoff(m, c.readout, method, cutoff, settings, finding=False) for c in choices]
    answers = _run(m, choices, genes, [es and [[e.start, e.end] for e in es] for es in per_gene], [E.TILE, E.STEP], method, weights, settings, fasta, device, api_key)

    def made(limit, results):
        new = _scored(genes, per_gene, results, limit, listed.elements if paired else None)
        above = sum(bool(r[3]) for r in new)
        what = f"scored the {sum(r[2] is not None for r in new)} of {len(listed.elements)} enhancers in reach"
        return new, what + (f", {above} at or above the cutoff ({limit:.3g})" if limit is not None else "")

    table = _answer(m, choices, limits, answers, genes, made, method, weights, settings, quiet, listed if paired else None)
    wide = sum(e.end - e.start > WIDE for e in listed.elements) if not quiet else 0
    if wide:
        print(f"{wide} of your regions {'is' if wide == 1 else 'are'} longer than {WIDE:,} bp. Only the DNA near the middle of a region counts, so "
              "split them, or use their summits", file=sys.stderr)
    return table


def predict_links(gene, cell_type=None, model="flashzoi", *, sliding=False, cutoff=None, include_gene=False, readout=None, tracks=None, weights=None,
                  fasta=None, device=None, api_key=None, quiet=False, **settings):
    """Find a gene's enhancers in a cell type, according to a model: its enhancer-gene links. Returns a table, the strongest first.

        e2g.predict_links("MYC", "K562")

    It looks at ENCODE's candidate regulatory elements (cCREs) in the DNA that the model reads around the gene, which are also the elements of E2GMap,
    and gives those that score at least the cutoff. `name` is the element's ENCODE accession, and `type` says what it is. `share` is its part of the gene's
    score over all its links, in percent: how the model divides the gene between them, and not how much expression would drop without one.

    sliding     look every 128 bp instead of at cCREs, and give the peaks: finds enhancers that ENCODE does not have
    cutoff      the score from which an element counts. By default, the model's score that finds 70% of the enhancers validated by CRISPRi in K562 cells.
    include_gene    keep the gene's own promoters and exons, which are left out
    The others are those of score(). A gene that is silent in the cell type gets links too, which mean nothing: see `predicted_expr`."""
    if "enhancers" in settings:
        raise ValueError("predict_links() finds the enhancers by itself. To score your own, use e2g.score()")
    if "method" in settings:
        raise ValueError("predict_links() uses gradients. For method='ism', use e2g.score() with a list of enhancers")
    settings, m = _checked(settings), find_model(model)
    genes, _ = _genes(gene, None, m.window)
    choices = m.choose(cell_type, readout, tracks)
    limits = [_cutoff(m, c.readout, "gradient", cutoff, settings, finding=True) for c in choices]
    among = [None if sliding else ccres.around(g.chrom, g.tss, _reach(g, m.window)) for g in genes]
    elements = [es and [[e.start, e.end] for e in es] for es in among]
    answers = _run(m, choices, genes, elements, [E.TILE, E.STEP], "gradient", weights, settings, fasta, device, api_key)

    def made(limit, results):
        new = [row for g, es, r in zip(genes, among, results) for row in _found(g, es, r, limit, include_gene)]
        n, other = len(new), sum(" of " in r[1].kind for r in new)
        what = f"found {n} {'place' if sliding else 'element'}{'s'[:n != 1]}"
        return new, what + (f", {other} of them in other genes' promoters or exons" if other else "")

    table = _answer(m, choices, limits, answers, genes, made, "gradient", weights, settings, quiet, None)
    table["share"] = 100 * table["score"] / table.groupby(["gene", "cell_type"])["score"].transform("sum")
    return table


def profile(gene, cell_type=None, model="flashzoi", *, signed=False, readout=None, tracks=None, weights=None, fasta=None, device=None,
            api_key=None, quiet=False, **settings):
    """How much a gene's predicted expression depends on each stretch of the DNA around it: all the DNA that the model reads.

        table = e2g.profile("MYC", "K562")
        table.plot("start", "score")       # a picture, if you have matplotlib
        e2g.save(table, "MYC.bedgraph")    # a track for a genome browser

    The table has a row for every 128 bp, and the columns of score(), which gives the same number to an enhancer in the middle of that stretch.

    signed      False: how much the DNA matters. True: in which direction, with scores above 0 where the DNA raises the gene's predicted expression and
                below 0 where it lowers it. The direction is much less certain than the size.
    The others are those of score()."""
    if "method" in settings:
        raise ValueError("profile() uses gradients, so leave method out")
    settings, m = dict(_checked(settings), **({"abs_map": False} if signed else {})), find_model(model)
    genes, _ = _genes(gene, None, m.window)
    choices = m.choose(cell_type, readout, tracks)
    limits = [_cutoff(m, c.readout, "gradient", None, settings, finding=False) for c in choices]
    answers = _run(m, choices, genes, [None] * len(genes), [BIN, BIN], "gradient", weights, settings, fasta, device, api_key)

    def made(limit, results):
        return [(g, E.Element(-1, g.chrom, a, b, f"{g.chrom}:{a}-{b}", ()), s,
                 None if limit is None else s >= limit and not E.in_gene(g, a, b, E.NEAR))              # as predict_links() has it
                for g, r in zip(genes, results) for (a, b), s in zip(r["elements"], r["score"]) if s is not None
                ], f"all {m.window:,} bp that the model reads, in steps of {BIN}"

    return _answer(m, choices, limits, answers, genes, made, "gradient", weights, settings, quiet, None)


def _answer(m, choices, limits, answers, genes, made, method, weights, settings, quiet, listed):
    """The table, and a line to the screen for each cell type. `made(cutoff, results)` gives the rows of a cell type, and a summary of them."""
    rows, about, expression = [], {"model": m.title, "method": method, "settings": settings, "cell_types": {}}, {}
    for choice, limit, results in zip(choices, limits, answers):
        new, summary = made(limit, results)
        rows += [(choice, *row) for row in new]
        expression.update({(choice.asked or choice.name, g.id): r.get("expression") for g, r in zip(genes, results)})
        about["cell_types"][choice.asked or choice.name] = {
            "readout": READOUT_NAMES[choice.readout], "sample": choice.name, "cutoff": limit, "tracks": [t["track"] for t in choice.tracks]}
        if not quiet:
            _tell(m, choice, weights, genes, results, summary)
    return _table(rows, about, listed, expression, {c.asked or c.name: limit for c, limit in zip(choices, limits)})


def _run(m, choices, genes, elements, tile, method, weights, settings, fasta, device, api_key):
    """The model's answer for each cell type, as engine.run() gives it."""
    shared = {"settings": settings, "genes": genes, "tile": tile, "fasta": _path(fasta), "device": device, "api_key": api_key, "elements": elements}
    return m.run([dict(m.job(c, method, weights), **shared) for c in choices]) if genes else [[]] * len(choices)


# ---- what to score -----------------------------------------------------------------------------------------------------
#: the engine's settings that have another name here, or that only belong to the papers' benchmarks
INSTEAD = {"assay": "use readout=", "replicates": "use weights=", "model": "use model=", "cell_type": "use cell_type=", "method": "use method=",
           "gencode": "the package always uses GENCODE 50", "screen": "pass your own pairs as enhancers=", "pair_filters": "filter your own table first"}


def _checked(settings) -> dict:
    """The engine's settings that a person changed. A misspelt argument would otherwise pass for one."""
    known = [name for name, *_ in explain.settings()]
    for name in sorted(set(settings)):
        if name in INSTEAD:
            raise ValueError(f"{name!r} cannot be changed here: {INSTEAD[name]}")
        if name not in known:
            near = difflib.get_close_matches(name, [*known, *score.__kwdefaults__, *profile.__kwdefaults__, *predict_links.__kwdefaults__, "gene", "cell_type",
                                                    "enhancers", "model"], n=1)
            raise ValueError(f"there is no argument {name!r}" + (f". Did you mean {near[0]!r}?" if near else "; e2g.help() lists the settings"))
    return {k: v.item() if hasattr(v, "item") else v for k, v in settings.items()}          # numpy's numbers as Python's


def _path(fasta):
    if fasta is None:
        return None
    path = os.path.abspath(os.path.expanduser(os.fspath(fasta)))
    if not os.path.exists(path):
        raise ValueError(f"there is no genome at {path}")
    if path.endswith((".gz", ".zip")):
        raise ValueError(f"unzip {os.path.basename(path)} first, and pass the unzipped file")
    return path


def _genes(gene, listed, window):
    """The genes asked for, each with the listed enhancers that could be in its reach (None: find them). The window is centred near
    the gene's start, or on the middle of its exons."""
    names = [gene] if gene is None or isinstance(gene, str) else list(gene)
    if not names or any(map(E.blank, names)):
        raise ValueError("which gene? Pass one, or enhancers with a gene column" if len(names) < 2 else "one of the genes is empty")
    genes = list({g.id: g for g in map(G.find, names)}.values())
    return genes, [None if listed is None else [e for e in listed.elements if e.chrom == g.chrom and abs(e.start - g.tss) < _reach(g, window)]
                   for g in genes]


def _reach(g, window):
    """How far from a gene's start the model could see anything, whichever way its window is centred."""
    return window + max((abs(p - g.tss) for e in g.exons for p in e), default=0)


def _pair(elements):
    """The genes that a table pairs its enhancers with, and the enhancers of each. A row whose gene is missing or unknown has none."""
    known: Dict[tuple, object] = {}
    for names in {e.genes for e in elements}:
        known[names] = next((g for g in map(_gene, names) if g), None)
    unknown = sorted({names[-1] for names, g in known.items() if names and not g})
    if unknown:
        print(f"{len(unknown)} gene name{'s'[:len(unknown) != 1]} could not be found, so their rows have no score: "
              f"{', '.join(unknown[:10])}{', ...' if len(unknown) > 10 else ''}", file=sys.stderr)
    by_gene: Dict[str, list] = {}
    for e in elements:
        g = known[e.genes]
        if g and e.chrom == g.chrom:
            by_gene.setdefault(g.id, [g, []])[1].append(e)
    return [g for g, _ in by_gene.values()], [es for _, es in by_gene.values()]


def _gene(name):
    try:
        return G.find(name)
    except ValueError:
        return None


def _cutoff(m, readout, method, cutoff, settings, finding):
    """The cutoff asked for, or the model's; it has none for other methods and settings, whose scores have other scales."""
    if cutoff is not None:
        return float(cutoff)
    if readout in m.cutoffs and method == "gradient" and not settings:
        return m.cutoffs[readout]
    if finding:
        raise ValueError(f"to find enhancers, pass cutoff=: {m.title} has none for {READOUT_NAMES[readout]}"
                         + (f" with {', '.join(settings)} changed" if settings and m.cutoffs else ""))
    return None


# ---- the answer --------------------------------------------------------------------------------------------------------
def _scored(genes, per_gene, results, cutoff, every):
    """(gene, enhancer, score, at or above the cutoff) for a person's own enhancers; `every`: all the rows of a paired table."""
    out = {}
    for g, es, result in zip(genes, per_gene, results):
        for e, s in zip(es, result["score"]):
            if s is not None or every is not None:
                out[e.row, g.id] = (g, e, s, None if s is None or cutoff is None else s >= cutoff)
    if every is None:
        return list(out.values())
    by_row = {row: values for (row, _), values in out.items()}
    return [by_row.get(e.row) or (None, e, None, None) for e in every]


def _found(g, among, result, cutoff, include_gene):
    """... and for the ones found, the strongest first: elements of ENCODE's registry, or the peaks of a sliding search (`among`: None)."""
    if among is None:
        found = [(result["score"][i], E.Element(-1, g.chrom, *result["elements"][i], "", ())) for i in E.summits(result["score"], cutoff)]
    else:
        found = [(s, e) for s, e in zip(result["score"], among) if s is not None and s >= cutoff]
    for s, e in sorted(found, key=lambda x: -x[0]):
        if include_gene or not E.in_gene(g, e.start, e.end, E.NEAR):
            yield g, e._replace(name=e.name or f"{g.chrom}:{e.start}-{e.end}", kind=G.at(g.chrom, e.start, e.end, g) or e.kind), s, True


def _tell(m, choice, weights, genes, results, outcome):
    """One line to the screen: what came out, and what was read; and one when the model cannot read a gene, or not all of it."""
    names = ", ".join(g.name for g in genes[:3]) + (f" and {len(genes) - 3} more gene{'s'[:len(genes) != 4]}" if len(genes) > 3 else "")
    samples = len({(t["source"], t.get("sample")) for t in choice.tracks})
    what = [m.title, *filter(None, [weights is not None and label(m.name, weights)]), READOUT_NAMES[choice.readout],
            f"{choice.name} ({samples} sample{'s'[:samples != 1]})"]
    notes = {t.get("note") for t in choice.tracks}
    what += [n for n in notes if n and len(notes) == 1]             # true of all it read
    print(f"{names}: {outcome}. {', '.join(what)}", file=sys.stderr)
    unread = [g.name for g, r in zip(genes, results) if not r.get("readable", True)]
    if unread:
        where = "at {} start sites" if choice.readout == "cage-every-tss" else "over {} exons"
        print(f"{', '.join(unread[:5])}: no score, because {m.title} predicts nothing {where.format('its' if len(unread) == 1 else 'their')}",
              file=sys.stderr)
    long = [g.name for g, r in zip(genes, results) if r.get("readable", True) and not r["window"][0] <= g.tss < r["window"][1]]
    if long:
        print(f"{', '.join(long[:5])}{', ...' if len(long) > 5 else ''}: {'this gene is' if len(long) == 1 else 'these genes are'} so long that "
              f"{m.title} cannot see the main start and the {READOUT_NAMES[choice.readout]} at once. To look around the start, pass readout='CAGE'",
              file=sys.stderr)


def _table(rows, about, listed, expression, limits):
    """The rows as a table. A paired table keeps its own order, row labels and other columns."""
    import pandas as pd
    d = pd.DataFrame([[g.name if g else "; ".join(e.genes), c.asked or c.name, e.chrom, e.start, e.end, e.name, e.kind,
                       abs((e.start + e.end) // 2 - g.tss) if g and e.chrom == g.chrom else None, s, None if s is None or not limits[c.asked or c.name] else s / limits[c.asked or c.name], None, above,
                       expression.get((c.asked or c.name, g.id)) if g else None, READOUT_NAMES[c.readout]]
                      for c, g, e, s, above in rows], columns=COLUMNS)
    d = d.astype({"score": float, "confidence": float, "share": float, "distance": "Int64", "predicted_link": "boolean", "predicted_expr": float})
    if listed is not None:
        theirs = listed.source.iloc[[e.row for _, _, e, _, _ in rows]]
        theirs = theirs.drop(columns=[c for c in listed.used if str(c).lower() in COLUMNS])                # the same as ours
        theirs = theirs.rename(columns={c: f"{c}_input" for c in theirs if str(c).lower() in COLUMNS})    # another column of that name
        d = pd.concat([d.set_axis(theirs.index), theirs], axis=1)
    d.attrs["e2gscore"] = about
    return d
