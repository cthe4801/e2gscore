# Reference

Every function of the Python package. The [guide](quickstart.md) shows how they are used. In Python, `help(e2gscore.score)` prints the same.

## score

```python
e2gscore.score(gene=None, cell_type=None, enhancers=None, model='flashzoi', *, readout=None, tracks=None, weights=None, method='gradient', cutoff=None, fasta=None, device=None, api_key=None, quiet=False, **settings)
```

```text
Score how strongly enhancers control a gene in a cell type, according to a model. Returns a table.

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
table.attrs["e2gscore"] holds the tracks, cutoffs and settings that were used.
```

## cell_types

```python
e2gscore.cell_types(search=None, model=None)
```

```text
The cell types and tissues you can name, in the order of the body's organs, and the readouts each model has of
them. cell_types("liver") shows the matching ones; cell_types(model="borzoi") those that one model has.
```

## help

```python
e2gscore.help(search=None, model='flashzoi', readout=None)
```

```text
Show every setting that score(), predict_links() and profile() take besides their own arguments: what it does, the values it can have, and the one
that is used unless you change it.

    e2g.help()                  # all of them
    e2g.help("gaussian")        # those that match a word
    e2g.score("MYC", "K562", "peaks.bed", gaussian_sigma=200)           # change one

model, readout      the model and the kind of data, whose matched protocol the values are: the same for every model, apart from its own needs
```

## install

```python
e2gscore.install(model, accept_terms=False)
```

```text
Set a model up before its first use, for example on a cluster's login node: its packages, and all of its weights. "all" sets up every
model, one after the other.

score() does this by itself when a model is not set up yet. Everything goes under E2GSCORE_HOME, by default ~/.cache/e2gscore.
accept_terms    accept the model's terms of use. AlphaGenome 1 needs it.
```

## models

```python
e2gscore.models()
```

```text
The models: how accurate each one is, what it takes, and its cutoffs.

Accuracy is the area under the precision-recall curve (auPRC) on the pairs of enhancer and gene that CRISPRi tested in
K562 cells and in astrocytes. A perfect model gets 1; the distance between enhancer and gene gets 0.44 in K562 and 0.38 in
astrocytes. The cutoff is the score that finds 70% of the enhancers validated in K562; a model that cannot see that many has none. The first readout of each model is the one
it uses unless you choose, or the cell type has no data of that kind.
```

## pr_curve

```python
e2gscore.pr_curve(table, truth='validated', *, label=None, ax=None)
```

```text
Draw the precision-recall curve of a table from score(), and return the area under it (auPRC).

    table = e2g.score(enhancers="pairs.tsv", cell_type="K562")          # pairs.tsv has a column that says which links are real
    e2g.pr_curve(table, "validated")

Precision is how many of the pairs that a cutoff calls links are real, and recall is how many of the real ones it finds. A perfect model
gets an area of 1; a random one gets the share of real pairs, which the dashed line shows.

truth       the column of the table that says which pairs are real: True/False or 1/0
label       a name for the curve
ax          matplotlib's axes, to draw several curves in one picture: e2g.pr_curve(table, ax=ax, label="Borzoi")
Pairs out of the model's reach count as the lowest score. Needs matplotlib.
```

## predict_links

```python
e2gscore.predict_links(gene, cell_type=None, model='flashzoi', *, sliding=False, cutoff=None, include_gene=False, readout=None, tracks=None, weights=None, fasta=None, device=None, api_key=None, quiet=False, **settings)
```

```text
Find a gene's enhancers in a cell type, according to a model: its enhancer-gene links. Returns a table, the strongest first.

    e2g.predict_links("MYC", "K562")

It looks at ENCODE's candidate regulatory elements (cCREs) in the DNA that the model reads around the gene, which are also the elements of E2GMap,
and gives those that score at least the cutoff. `name` is the element's ENCODE accession, and `type` says what it is. `share` is its part of the gene's
score over all its links, in percent: how the model divides the gene between them, and not how much expression would drop without one.

sliding     look every 128 bp instead of at cCREs, and give the peaks: finds enhancers that ENCODE does not have
cutoff      the score from which an element counts. By default, the model's score that finds 70% of the enhancers validated by CRISPRi in K562 cells.
include_gene    keep the gene's own promoters and exons, which are left out
The others are those of score(). A gene that is silent in the cell type gets links too, which mean nothing: see `predicted_expr`.
```

## profile

```python
e2gscore.profile(gene, cell_type=None, model='flashzoi', *, signed=False, readout=None, tracks=None, weights=None, fasta=None, device=None, api_key=None, quiet=False, **settings)
```

```text
How much a gene's predicted expression depends on each stretch of the DNA around it: all the DNA that the model reads.

    table = e2g.profile("MYC", "K562")
    table.plot("start", "score")       # a picture, if you have matplotlib
    e2g.save(table, "MYC.bedgraph")    # a track for a genome browser

The table has a row for every 128 bp, and the columns of score(), which gives the same number to an enhancer in the middle of that stretch.

signed      False: how much the DNA matters. True: in which direction, with scores above 0 where the DNA raises the gene's predicted expression and
            below 0 where it lowers it. The direction is much less certain than the size.
The others are those of score().
```

## save

```python
e2gscore.save(table, path)
```

```text
Write a table from score() to a file. The name's ending says how:

links.bedpe     arcs from each enhancer to its gene's start, for IGV
links.bed       the enhancers, for any genome browser
MYC.bedgraph    the scores along the genome, for any genome browser: for a profile()
links.csv       the table, with commas; links.xlsx: for Excel; any other ending: with tabs
```

## tracks

```python
e2gscore.tracks(model, cell_type=None)
```

```text
A model's own expression tracks: all of them, or those of one cell type. `used` marks the ones that
score(cell_type=...) reads, and `note` says why another is left out. To choose your own, pass their numbers from the
`track` column: score(tracks=[...]).
```

## wrap

```python
e2gscore.wrap(predict, *, window, bin_size, tracks, bins=None, strands=None, readout='RNA-seq', framework=None, name='your model')
```

```text
Make a model of your own ready for score(model=...).

predict     a function from DNA, shape (window, 4) with columns A, C, G and T, to predictions, shape (bins, tracks), in
            signal units (not log or otherwise squashed). For a PyTorch network that takes (batch, 4, length) and
            returns (batch, tracks, bins): lambda x: net(x.T[None])[0].T
window      the DNA it reads, in bp
bin_size    bp in one prediction bin
tracks      for each cell type, the columns of the predictions to read: {"K562": [0, 1], "liver": [2]}
bins        how many bins it predicts, in the middle of the window. By default, all of it.
strands     each column's strand, "+", "-" or "." (both). Leave it out when the tracks are unstranded.
readout     "RNA-seq" is read over the gene's exons, "CAGE" at its main transcription start, and "CAGE at every TSS" at all of them
framework   "pytorch", "jax" or "tensorflow", when more than one of them is imported
```
