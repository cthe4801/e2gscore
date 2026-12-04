# E2GScore

**Which enhancers control a gene?** E2GScore asks a DNA sequence model. Give it a gene and a cell type; it returns the
enhancers and how strongly each one drives the gene, according to the model you choose.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cthe4801/e2gscore/blob/main/docs/tutorial.ipynb)
Try it in your browser on a free GPU, with nothing to install, or [read the tutorial](https://github.com/cthe4801/e2gscore/blob/main/docs/tutorial.ipynb) with its results.

```bash
pip install e2gscore
```

```python
import e2gscore as e2g

e2g.predict_links("ALB", "liver")                      # find a gene's enhancers
e2g.score("ALB", "liver", "chr4:73378900-73379235")    # score one enhancer for a gene
e2g.score("ALB", "liver", "peaks.bed")                 # ... or a list of them
e2g.score(enhancers="pairs.tsv", cell_type="liver")    # ... or pairs of enhancer and gene, for many genes
e2g.profile("ALB", "liver")                            # score all the DNA around a gene
```

Each call gives back a table with the same columns. This is the first one:

```
  gene cell_type chrom     start       end          name             type  distance     score  confidence      share  predicted_link  predicted_expr  readout
0  ALB     liver  chr4  73378900  73379235  EH38E3588737  distal enhancer     25220  0.004263    4.723974  20.636315            True      103.447063  RNA-seq
1  ALB     liver  chr4  73397635  73397930  EH38E3588744  distal enhancer      6505  0.003330    3.689760  16.118431            True      103.447063  RNA-seq
2  ALB     liver  chr4  73375308  73375655  EH38E3588734  distal enhancer     28806  0.002289    2.536896  11.082235            True      103.447063  RNA-seq
...
```

That's all you need. It works the same on Windows, Mac and Linux. The first call sets the model up by itself, which takes a few minutes. After that, a
gene takes seconds with an NVIDIA GPU and minutes without one, and anything else you ask about it is instant. You don't need a genome file, an annotation, or track numbers. Coordinates are
human **hg38** (GRCh38).

## Choose a model

The default is Flashzoi: free to use, accurate, and quick. Any other works the same way, in every call: `e2g.predict_links("ALB", "liver", model="borzoi")`.

| `model=` | finds validated enhancers: K562 / astrocytes | time per gene: 8 GB GPU / no GPU | free to use |
|---|---|---|---|
| `alphagenome2` | 0.80 / 0.68 | 12 s, on DeepMind's servers. It asks for a free [key](https://deepmind.google.com/science/alphagenome) | for non-commercial work |
| `alphagenome` | 0.78 / 0.63 | 48 s / 8 min | for non-commercial work |
| `cerberus` | 0.72 / 0.57 | 1 min / 15 min | yes |
| **`flashzoi`** | 0.72 / 0.54 | 24 s / 3 min | yes |
| `ntv3` | 0.66 / 0.54 | 1 min / 10 min. It asks for a free Hugging Face account | for non-commercial work |
| `borzoi` | 0.67 / 0.45 | 24 s / 4 min | yes |
| `enformer` | 0.58 / 0.38 | 6 s / 1 min | yes |
| your own | | see below | |

Every model runs on every computer with 16 GB of memory. The times are for a small NVIDIA GPU (8 GB) and for 8 processor cores; a
large GPU, such as an H200, is about ten times faster. A GPU is used by itself; of several, the one with the most free memory. To choose, add `device="cpu"` or
`device="cuda"`.

The accuracy numbers are the area under the precision–recall curve against CRISPRi experiments: 1 is perfect, and the distance between
enhancer and gene alone gets 0.44 and 0.38. `e2g.models()` has them for every model and kind of data, with the cutoffs.

Some models were trained several times, and E2GScore averages them all, which gives the cleanest result. To use only one of them, such as
Borzoi's replicate 3, add `weights=3`. It is noisier: a search finds more places, and fewer of them are right.

## Name a cell type or tissue

Write it as you would say it: `"liver"`, `"fetal liver"`, `"CD8 T cell"`, `"HUVEC"`, `"hippocampus"`, `"K562"`. The same name
works for every model. Where a model has no such sample, the message says what it does have. Some cells, such as microglia
and podocytes, are only in AlphaGenome 2's single-cell data.

```python
e2g.cell_types()    # all 1,250, from brain to blood, with the models that have each one
e2g.cell_types("T cell")
```

**Want to choose the exact data?** Each model was trained on its own samples. Look at them, and pick:

```python
e2g.tracks("borzoi", "liver")                      # Borzoi's own liver tracks; `used` marks the default
e2g.score("ALB", model="borzoi", tracks=[6437])    # read only that one
```

## Choose how the gene's expression is read

Each model uses the kind of data it does best with. To choose another, add `readout=`:

| `readout=` | reads | the DNA is centred on |
|---|---|---|
| `"RNA-seq"` | RNA-seq over the gene's exons | the middle of the gene |
| `"CAGE"` | CAGE at the gene's main transcription start (MANE Select) | that start |
| `"CAGE at every TSS"` | CAGE at all of the gene's starts | the middle of the gene |

AlphaGenome 1 also has `"PRO-cap"`, and AlphaGenome 2 `"single-cell RNA-seq"`. Everything else is the same for every model and readout: the matched
protocol of the E2GScore preprint.

## Read the result

- **`score`**: how much the gene's predicted expression depends on the enhancer's DNA. Compare scores within one model and one
  `readout`.
- **`confidence`**: the score as a multiple of the model's cutoff. 1 is only just a link, and the higher, the more likely it's real. How likely depends on the model,
  so don't compare it between models. In the K562 CRISPRi screen, Flashzoi's links above 5 were real nine times in ten, and those between 1 and 1.5 one time in three.
- **`share`**: the enhancer's part of the gene's links, in percent: the shares of a gene in a cell type add up to 100. It can be compared between models, unlike
  the score. It's a share of the model's signal, and not how much the gene's expression would drop without the enhancer; `method="ism"` is for that. Only
  `predict_links()` gives it.
- **`predicted_link`**: whether the model predicts that the enhancer controls the gene: its score reaches the cutoff, which finds 70% of the enhancers
  that CRISPRi validated in K562 cells. In other cell types, take it as a guide.
- **`predicted_expr`**: how strongly the model predicts the gene in that cell type. Near 0, the gene is silent there, and its links mean nothing: *ALB* is
  103 in liver and 0.5 in K562. Compare it between cell types, for one gene and one model.
- **`distance`**: from the enhancer's middle to the gene's transcription start, in bp.
- **`name`** and **`type`**: the element's ENCODE accession, and what ENCODE says it is. Another gene's promoter or exon says so, such as `promoter of AFP`.
  The gene's own promoters and exons are left out, and so is anything within 500 bp of its start, where an element cannot be told from the promoter.

Only the DNA within about 1,200 bp of an enhancer's middle counts, so give regions of 500 to 2,500 bp, such as ATAC-seq or DNase peaks.
Enhancers further from the gene than the model can see are left out; if your table has a `gene` column, every row stays, in order,
with an empty score.

These are predictions. A high score says that the model uses that DNA to predict the gene, not that the enhancer is proven.

```python
e2g.save(table, "links.bedpe")    # arcs from each enhancer to its gene, for IGV; also .bed, .csv, .xlsx
```

## How links are found

`predict_links()` scores the candidate regulatory elements of ENCODE's registry (cCREs) that are in the model's reach of the gene, as E2GMap does, and gives
those that reach the cutoff. To look everywhere instead, every 128 bp, add `sliding=True`: it finds the peaks, also where ENCODE has no element.

```python
e2g.predict_links("ALB", "liver", sliding=True)
```

## See the whole region

```python
table = e2g.profile("ALB", "liver")    # a row for every 128 bp that the model reads
table.plot("start", "score")           # a picture, if you have matplotlib
e2g.save(table, "ALB.bedgraph")        # a track for IGV or the UCSC Genome Browser
```

With `signed=True`, scores above 0 mark DNA that raises the gene's predicted expression, and scores below 0 DNA that lowers it. The direction is much
less certain than the size, so take it as a hint.

## Test the links against known ones

```python
table = e2g.score(enhancers="pairs.tsv", cell_type="K562")    # pairs.tsv has a column, `validated`, that says which links are real
e2g.pr_curve(table, "validated")                              # draws the precision-recall curve, and gives the area under it
```

## Change the protocol

Scores use the matched protocol of the E2GScore preprint. `e2g.help()` lists its settings, what each one does, and the values it takes. Change any of them by
adding it, for every model:

```python
e2g.score("MYC", "K562", enhancers="peaks.bed", gaussian_sigma=200)    # weigh the DNA closer to an enhancer's middle
e2g.score("MYC", "K562", enhancers="peaks.bed", method="ism")          # change the DNA, instead of using gradients
```

The cutoffs belong to the default settings. With others, pass your own `cutoff=`, such as the score that 70% of the enhancers you trust reach:
`trusted["score"].quantile(0.3)`.

## More than one gene, cell type, or list

```python
e2g.predict_links(["ALB", "APOB", "TTR"], cell_type=["liver", "HepG2"])
e2g.score(enhancers="pairs.tsv", cell_type="K562")    # a table with a gene column
```

The model runs once for each gene, however many enhancers you list for it, so one pair takes as long as a hundred. For more than a few dozen
genes, pass your own genome (`fasta="hg38.fa"`), so that nothing is downloaded, and score the table in parts, so that you can stop and go on.

## Use your own model

Any function from DNA to predictions, in PyTorch, JAX or TensorFlow:

```python
mine = e2g.wrap(lambda x: net(x.T[None])[0].T,    # (window, A C G T) -> (bins, tracks)
                     window=524_288, bin_size=32, tracks={"K562": [0, 1]})
e2g.score("MYC", cell_type="K562", enhancers="peaks.bed", model=mine)
```

## In a terminal

```bash
e2gscore predict-links ALB --cell-type liver --out links.tsv
e2gscore score ALB --cell-type liver --enhancers peaks.bed --out scores.tsv
e2gscore cell-types liver
```

## If something goes wrong

- **`pip` says "externally-managed-environment"** (Python from Homebrew, Debian or Ubuntu). Make a folder for it first:
  `python3 -m venv e2g`, then `e2g/bin/pip install e2gscore`, and start Python with `e2g/bin/python`.
- **`pip` tries to build numpy or pandas**, on a very old Linux. Use `pip install --only-binary :all: e2gscore`.
- **Not enough disk space.** A model takes 2 to 7 GB, and 7 to 12 GB with an NVIDIA GPU, in `~/.cache/e2gscore`. Set the environment variable
  `E2GSCORE_HOME` to a folder on a larger disk. On a Mac, that disk must not be in exFAT format, as most USB sticks are.
- **A computer with 8 GB of memory.** Use `model="alphagenome2"`, which runs on DeepMind's servers.
- **On Windows, a message about the Microsoft Visual C++ Redistributable.** Install it from the link in the message, once.

## More

- Every function and its options: [the reference](https://github.com/cthe4801/e2gscore/blob/main/docs/reference.md).
- **On a cluster** whose computers have no internet access, run `e2gscore install flashzoi`, or `e2gscore install all`, on the login node first (with `E2GSCORE_HOME` on a shared disk), and pass your own genome
  (`fasta="hg38.fa"`) when you score.
- The method, and how well each model does: [the E2GScore preprint](https://doi.org/10.64898/2026.11.24.769033).
- The code, and how to cite it: [github.com/cthe4801/e2gscore](https://github.com/cthe4801/e2gscore). The licences of the models
  and of what you compute with them differ; `NOTICE.md` in the package lists them.
