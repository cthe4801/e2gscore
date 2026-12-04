# The Python package

`pip install e2gscore` gives people three calls: `score()`, `predict_links()` and `profile()`. The scoring itself stays in one place, the engine
(`score_eg.py`, its backends and `addons/`): the package turns names into what the engine needs, runs it where the model can
run, and returns a table. People's guide: [quickstart](quickstart.md).

## What happens in a call

```
score("ALB", "liver", "peaks.bed", "borzoi")                                scoring.py
  "borzoi"    -> a Model: its readouts, cutoffs, settings file              catalog.py
  "ALB"       -> a gene: transcription start, exons                         genes.py       data/genes.tsv.gz
  peaks.bed   -> enhancers                                                  enhancers.py
  "liver"     -> the model's tracks that measure liver                      celltypes.py   data/cell_types.tsv, data/tracks/
  a job       -> scores                                                     environments.py, worker.py, engine.py, weights.py
                 the DNA it needs, fetched                                  genome.py
  scores      -> a table, with the cutoff applied                           scoring.py
```

| file | what it does |
|---|---|
| `engine.py` | runs a job on the engine: the only file that imports it |
| `environments.py` | where a model runs: an environment of its own, made by the first call that uses it |
| `weights.py` | the weights: where each file comes from, and which of a model's trained copies to use |
| `worker.py` | the process that keeps a model loaded between calls |
| `ask.py` | questions to the person: to accept a model's terms, or paste a key |
| `alphagenome2.py` | the same job, through DeepMind's API |
| `cerberus.py` | Cerberus's two GPU kernels in plain PyTorch, so that it runs on any computer |
| `internet.py` | downloads |
| `custom.py` | a person's own model, from `wrap()` |
| `ccres.py` | ENCODE's candidate regulatory elements, for `predict_links()` |
| `evaluate.py` | the precision-recall curve |
| `explain.py` | `help()`: every setting and what it does |
| `files.py` | writing a table, also for a genome browser |
| `cli.py` | the command line: the same functions |

A **job** is a dictionary of plain values (its fields are listed in `engine.py`), so the same one can run here, in another
Python, or, one day, on a cluster.

To develop: `E2GSCORE_PYTHON_BORZOI=here` runs Borzoi in the Python you are in, which then needs its packages
(`requirements-borzoi.txt`); a path runs it in that Python. `E2GSCORE_HOME` moves everything the package keeps.

## Add a function, such as `e2gscore.map()`

Write it in a file of its own, next to `scoring.py`, and import it in `__init__.py`. It needs no new machinery:

```python
from . import genes
from .catalog import find

def map(cell_type, model="flashzoi", ...):
    m = find(model)
    choice, = m.choose(cell_type, None, None)                   # its tracks
    results, = m.run([dict(m.job(choice, "gradient"), genes=..., elements=..., settings={}, tile=[500, 250])])
```

Name the file anything but the function: `from .map import map` would hide the file.

## Add a model

1. Register it with the engine ([extending](extending.md#add-a-model)) and import the registration in `engine.load()`.
2. `catalog.MODELS`: its name, the DNA it reads, its readouts with the best one first, each with its cutoff and accuracy, and the time a gene
   takes. `environments.SETUPS`: its packages. `weights.FILES`: its weights, with their checksums.
3. `data/tracks/<name>.tsv`: its expression tracks (below).
4. Its settings files, `configs/preprint/green-t1-<code>-rna.yaml` and so on, and one line for each new file in
   `pyproject.toml`.
5. `python3 tests/test_package.py`, which checks every model in the catalog, and `python3 tests/weights/check_package.py <name>`, which runs it.

Every readout of every model has a cutoff and an accuracy, worked out in the same way. The cutoff is the score that finds 70% of the enhancers
validated in the K562 CRISPRi screen, and the accuracy is the average precision over every pair that each screen tested (a pair out of the model's
reach scores 0).

**Every model has to run on every computer**: Windows, Mac and Linux, with or without an NVIDIA GPU. So a model needs no compiler, no `git`, and no
package that exists for one system only. `environments.TORCH` is the PyTorch that every model uses, because it exists for all of them; older
computers get `OLD`.

## Add or correct a cell type

`data/cell_types.tsv` has one row per sample, **in the order people see it**: organ system, organ, then the tissue, its parts,
its cells, cells differentiated in vitro, and the cell lines that came from it. To add one, insert a row where it belongs.

| column | |
|---|---|
| `system`, `organ` | the organ it was taken from. A cell line belongs to the organ of its donor cells, and a cell differentiated in vitro to the organ it models. Blood and immune cells follow their lineage. |
| `id` | its ontology ID: UBERON (tissue), CL (cell type), EFO, CLO or Cellosaurus `CVCL:` (cell line) |
| `name` | its official name |
| `everyday_names` | names that mean **this sample only**, the usual one first: `HUVEC` |
| `search_words` | words that find it but may fit others: `melanoma cell line` |
| `kind` | tissue, primary cell, differentiated in vitro, cell line |
| `includes` | for a general type: the types to read where a model has no track for it (`astrocyte`: of the cortex, of the cerebellum) |

`data/tracks/<model>.tsv` says what each of a model's tracks measures.

| column | |
|---|---|
| `track` | its number in the model (for AlphaGenome 2, the condition) |
| `assay`, `strand` | `rnaseq`, `cage` or `single-cell`; `+`, `-`, or `.` for both |
| `cell_type`, `stage` | the `id` of its sample; `fetal`, `postnatal` or empty |
| `used` | `1` if a name reads it: untreated, whole cells, healthy, both strands |
| `scale` | how the model scaled it; tracks on different scales are never averaged |
| `sample`, `source` | the sample in its makers' words, and its accession (ENCODE, FANTOM5, GTEx) |
| `note` | why it is not used: `treated with ...`, or `measured lung epithelium` for a sample that is not what its label says; or `strand labels corrected` |

For K562 and astrocytes, the `used` tracks are exactly those of the papers, and the tests hold them to it. NTv3's list is under
its licence, so it is read from the person's own copy.

**Check the strands of new tracks.** Predict a few housekeeping genes on both strands: the track of the gene's strand should have
nearly all of the signal. Ten RNA-seq datasets that Borzoi, Flashzoi and NTv3 learned from are labelled the wrong way round. The
tables correct nine of them; K562's is read as labelled, as in the papers, where it is one of ten samples.

## Data sources

Genes: GENCODE 50 and HGNC (`scripts/build_gene_table.py`). Samples: the models' own track lists, ENCODE, FANTOM5, GTEx and
Cellosaurus. Organ order: the Human Protein Atlas.

## Release

1. Set the version in `e2gscore/__init__.py`, and run `python3 tests/run_all.py` (package and engine). After a change to a function's description,
   `python3 scripts/make_reference_doc.py` writes it into `docs/reference.md`.
2. On GitHub, **Actions → package → Run workflow** runs models with their real weights on Windows, Macs and Linux, against the shipped scores.
   Every change to the package runs its tests on them by itself.
3. Add the version to `CHANGELOG.md`. Then, on GitHub, **Releases → Draft a new release** with the tag `v<version>`: publishing it uploads the same
   version to PyPI.

The wheel takes the engine from the repository's root (`pyproject.toml`, `force-include`), so there is one copy to maintain.
