# E2GScore

[![PyPI](https://img.shields.io/pypi/v/e2gscore?label=PyPI&color=blue)](https://pypi.org/project/e2gscore/)
[![Tests](https://github.com/cthe4801/e2gscore/actions/workflows/package.yml/badge.svg)](https://github.com/cthe4801/e2gscore/actions/workflows/package.yml)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-2026.11.24.769033-blue)](https://doi.org/10.64898/2026.11.24.769033)

Score enhancer–gene pairs with a sequence-to-function model, evaluate the scores against CRISPRi screens, and map
enhancer–gene links genome-wide (E2GMap).

**Browse the genome-wide enhancer–gene map at [e2gscore.com](https://e2gscore.com).**

## Quick start

```bash
pip install e2gscore
```

```python
import e2gscore as e2g
e2g.predict_links("ALB", "liver")         # find the enhancers of ALB in liver
e2g.score("ALB", "liver", "peaks.bed")    # or score yours
```

The first call sets up the model by itself. Cell types go by name, and no genome or annotation file is needed. See the [guide](docs/quickstart.md), the
[tutorial](docs/tutorial.ipynb), every function in the [reference](docs/reference.md), and the [changelog](CHANGELOG.md). The rest of this page is for re-running the papers.

## The papers

This repository holds the code, the configurations, the CRISPRi benchmark tables and the per-pair scores of two papers:

- **Preprint:** *Benchmarking sequence-to-function models and mapping enhancer–gene interactions with E2GScore*
  (bioRxiv, 2026; [doi:10.64898/2026.11.24.769033](https://doi.org/10.64898/2026.11.24.769033)).
- **Workshop paper:** *Benchmarking the Protocol, Not Just the Model: Failure Modes in Zero-Shot Enhancer–Gene
  Linking* (ICBINB-BIO workshop, NeurIPS 2026; [OpenReview](https://openreview.net/forum?id=xcyw2PR0ZJ)).

**Versions.** This version, tagged `preprint-v1`, accompanies the preprint and still re-runs every experiment of the
workshop paper (its configs, score tables and ledger rows are here). The code as released with the workshop paper is
tagged `icbinb-bio-2026`; it includes `scripts/reproduce_paper.py`, which recomputes every number of that paper from
the shipped score tables without a GPU:

```bash
git checkout icbinb-bio-2026   # the workshop paper's version; its README explains the steps
```

A sequence model does not output an enhancer–gene score. The score comes from a procedure wrapped around the
model, with 43 settings: which track to read, where to centre the input, gradients or mutagenesis, how to
normalise, and so on. `score_eg.py` is that procedure, the same code for every model (42 settings; `score.py` adds
the 43rd, `readout_tss_set`), and one YAML file in `configs/` or `configs/preprint/` fixes the settings. `score.py`
runs it with every model and screen of both papers.

| | |
|---|---|
| **models** | Enformer, Borzoi, Flashzoi, Cerberus, NTv3, AlphaGenome 1 (local weights), AlphaGenome 2 (DeepMind's API) |
| **CRISPRi screens** | K562 (Gschwind et al.), primary astrocytes (Green et al.), Fulco 2019, Gasperini 2019, FlowFISH+ |
| **comparators** | ENCODE-rE2G and EGrf refit with hold-one-chromosome-out cross-validation (`experts/`); ABC, ABC* and distance (`scripts/baselines/`) |

Names: the K562 screen is `gschwind`, and the astrocyte screen is `green` (NHA in the preprint's tables, `nha` in
the expert models' files and the AlphaGenome 2 tables).

## Install

Cloning downloads about 0.65 GB and takes about 1.3 GB of disk, most of it the score tables in `scores/`.

```bash
git clone https://github.com/cthe4801/e2gscore.git && cd e2gscore
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-base.txt   # numpy and PyYAML: evaluation, --print-config and the CPU tests
python3 tests/run_all.py               # check the install: every CPU test this environment can run (2 minutes)
```

## Evaluate the shipped score tables

The per-pair scores behind every result are in `scores/`; evaluating them needs no GPU:

```bash
python3 scripts/evaluate.py scores/preprint/k562/gschwind-t1-ag-cage-mane.scores.tsv.gz \
    scores/preprint/k562/gschwind-t1-enf-cage-mane.scores.tsv.gz              # K562
python3 scripts/evaluate.py scores/preprint/astrocytes/green-t1-ag-cage-mane.scores.tsv.gz \
    scores/preprint/astrocytes/green-t1-enf-cage-mane.scores.tsv.gz           # astrocytes
```

Each table names the screen it was scored on (its `screen` column), so the one command evaluates any screen;
`--screen S` names it for a table without the column. Each command prints, in seconds, auPRC with a 95% interval per
table and their paired differences, on all pairs and on the pairs each model's input window reaches, overall and by
distance:

```
support            bin          arm                                            auPRC            95% CI       n   pos   cov+
all                All          green-t1-ag-cage-mane                         0.6187 [0.5044, 0.7165]   2,303   133 100.0%
all                All          green-t1-enf-cage-mane                        0.3769 [0.2647, 0.5036]   2,303   133 100.0%
...
```

These are quick statistics, not the papers' ([docs/rerun.md](docs/rerun.md#evaluating) says how they differ).

## Score pairs with a model

This needs the model's packages and the hg38 genome. A GPU is strongly recommended for full runs.

```bash
python3.9 -m venv .venv-enformer && . .venv-enformer/bin/activate   # tested on 3.9; torch 2.7.1 needs 3.9 to 3.13
pip install -r requirements-enformer.txt
wget https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz && gunzip hg38.fa.gz

# one astrocyte gene on the CPU: under a minute on 8 cores, about 9 GB of memory
python3 score.py --config configs/preprint/green-t1-enf-cage-mane.yaml \
    --only-genes ENSG00000122861 --device cpu --fasta hg38.fa --out one_gene.tsv

# the whole astrocyte screen (2,307 pairs; 2,303 scored under GENCODE v50) on a GPU
python3 score.py --config configs/preprint/green-t1-enf-cage-mane.yaml --fasta hg38.fa --out scores.tsv
```

The output has one row per pair with its `score`. A re-run agrees with the shipped tables to about 1e-3 relative
(the one-gene run above: 3.8e-4), not bit for bit, since the tables were computed on GPUs; a CPU re-run of another
gene may need `--rtol 2e-3` ([docs/scoring.md](docs/scoring.md#determinism)). This checks it pair by pair:

```bash
python3 scripts/compare_scores.py one_gene.tsv scores/preprint/astrocytes/green-t1-enf-cage-mane.scores.tsv.gz
```

| model | install | weights |
|---|---|---|
| Enformer | `requirements-enformer.txt` | downloaded automatically (pinned revision) |
| Borzoi | `requirements-borzoi.txt` | downloaded automatically (pinned revisions) |
| Flashzoi | `requirements-borzoi.txt` | downloaded automatically (pinned revisions) |
| Cerberus | `requirements-cerberus.txt` (NVIDIA GPU) | baskerville's download script: see the file |
| NTv3 | `requirements-ntv3.txt` | gated: accept the licence, then `python3 scripts/fetch_ntv3.py --root <dir>` |
| AlphaGenome 1 | `requirements-alphagenome.txt` (Python 3.12 or newer) | converted from DeepMind's release: see the file |
| AlphaGenome 2 | `scripts/alphagenome2/requirements.txt` | none: an API key; `scripts/alphagenome2/` |

Use a separate virtual environment for each model: their dependencies conflict. On the CPU an AlphaGenome 1 gene
takes about 45 CPU-minutes and 40 GB of memory. In-silico mutagenesis is cached: each shuffle re-runs only the part
of the model it can reach, 1.6 to 5.2 times faster than a whole forward pass (`--full-ism`), with scores within a few
parts in 100,000 of the score scale. `--lean-alphagenome` computes AlphaGenome 1 input gradients in less GPU memory.
More in [docs/scoring.md](docs/scoring.md).

## Change the protocol

```bash
# show all 43 settings of a config
python3 score.py --config configs/preprint/green-t1-enf-cage-mane.yaml --print-config

# change settings without editing the file, e.g. move the TSS to the RefSeq rule and read only the cortex
# astrocyte tracks (the model's environment and the genome, as above)
python3 score.py --config configs/preprint/green-t1-enf-cage-mane.yaml --set screen=green-refseq \
    --set cell_type=astrocytes-cortex --fasta hg38.fa --out scores.tsv
```

Every setting and its allowed values: [docs/parameters.md](docs/parameters.md). A combination that makes no sense
is refused with a message that says why.

## Re-run any experiment of either paper

[`reproducing.tsv`](reproducing.tsv), the ledger, has one row per table in `scores/`: the config, the `--set`
overrides and the anchors file that produce it, the figures and tables that use it, the paper (`icbinb`,
`preprint` or `both`) and a note with the run's flags. The row

```
scores/unified-t1/unified-t1-N1-enformer-single-tss-agnostic.scores.tsv.gz  configs/unified-t1-backbone-enformer.yaml  anchor=single-tss cell_type=all
```

whose note ends `run with --free-mean-subtract (implies --free-grid)`, is the command

```bash
python3 score.py --config configs/unified-t1-backbone-enformer.yaml --set anchor=single-tss --set cell_type=all \
    --free-mean-subtract --fasta hg38.fa --out N1.scores.tsv
```

[docs/rerun.md](docs/rerun.md) explains every column, the tables derived from a run and the ones that are not
E2GScore runs, and how to check a re-run against the shipped table. The table names are decoded in
[scores/preprint/README.md](scores/preprint/README.md).

## Map enhancer–gene links genome-wide (E2GMap)

`e2gmap/` scores every protein-coding gene against every candidate element within reach, with AlphaGenome 1 input
gradients under one E2GScore protocol, and writes the map's release files: see [e2gmap/README.md](e2gmap/README.md).
The published map is browsable at [e2gscore.com](https://e2gscore.com).

## Extend it

New CRISPRi screens, cell types, models, implementations of a model and attribution methods are add-ons: modules that
register with the engine through `addons/registry.py` and load with `python3 score.py --addon <module>`, so
`score_eg.py` does not change. A model is an adapter, `backend_<model>.py`, which needs only a `forward` method ([what
the others add](docs/extending.md#add-a-model)), and a registration in `addons/`. The shipped add-ons are the worked
examples: `addons/tss_rules.py` (screens), `addons/astrocytes.py` (a screen in a new cell type),
`addons/ntv3_register.py` (a model) and `addons/backend_alphagenome_lean.py` (a second implementation of a model). A
model whose `forward` is split into `encode` and `decode` gets cached ISM too. See
[docs/extending.md](docs/extending.md), and [e2gmap/README.md](e2gmap/README.md#change-the-map) for the map's genes,
elements and readouts.

## What is where

| path | what it is |
|---|---|
| `score.py` | the launcher: the engine with every model, screen and option of both papers |
| `score_eg.py`, `backend_*.py`, `backends_shared.py` | the scoring procedure, one adapter per model, and what the adapters share (the TF32 pin, the weights hash) |
| `addons/` | the registrations `score.py` loads (models, the astrocyte screen, TSS rules, readouts, fast paths) and `registry.py`, through which your own load with `--addon` |
| `configs/`, `configs/preprint/` | one protocol file per experiment (workshop paper; preprint) |
| `reproducing.tsv` | the ledger: which config and overrides produce each score table, and where it is used |
| `scores/` | the per-pair scores: the workshop paper's runs (`scores/unified-t1/`), its reproductions of published protocols (`scores/avsec2021/`, `scores/avsec2026/`, `scores/linder2025/`), the baselines (`scores/baselines/`) and the preprint's tables (`scores/preprint/`); gzipped TSV, with a manifest beside each table an E2GScore run produced |
| `inputs/` | the CRISPRi screen tables, their TSS-rule variants, the Linder et al. (2025) authors' tables, and the map's gene list and element registry |
| `data/` | gene annotations, TSS sets, major-TSS anchors, the baselines' inputs and Cerberus's track table ([docs/data.md](docs/data.md)) |
| `e2gmap/` | the genome-wide map pipeline |
| `experts/` | the expert models refit with hold-one-chromosome-out cross-validation |
| `scripts/` | evaluation and checks, derivations of tables from runs, AlphaGenome 2, builders of the inputs ([index](scripts/README.md)) |
| `tests/` | checks without weights (`tests/test_*.py`, all run by `python3 tests/run_all.py`) and on a model's real weights (`tests/weights/`): [tests/README.md](tests/README.md) |
| `e2gscore/`, `pyproject.toml` | the Python package ([quick start](docs/quickstart.md), [how it is built](docs/package.md)) |
| `docs/` | [parameters](docs/parameters.md), [running the models](docs/scoring.md), [re-running an experiment](docs/rerun.md), [extending](docs/extending.md), [baselines](docs/baselines.md), [data](docs/data.md) |
| `requirements-*.txt` | one environment per model; `requirements-base.txt` for everything without a model |
| `AGENTS.md` | the same instructions in a compact form for coding agents |
| `LICENSE`, `licenses/`, `NOTICE-*.md`, `LEGALLY_BINDING_TERMS_OF_USE.txt` | the licences and terms (below) |

## Licence

The code is under the MIT licence (`LICENSE`, which also carries the licence of the dinucleotide shuffle that
`score_eg.py` takes from kundajelab/deeplift). These files are not:

- Files computed with **AlphaGenome**, listed in `NOTICE-AlphaGenome.md`, are provided under the
  [AlphaGenome Output Terms of Use](http://deepmind.google.com/science/alphagenome/output-terms) (a copy in
  `licenses/`; `LEGALLY_BINDING_TERMS_OF_USE.txt`): non-commercial use only, and training machine-learning models on
  them is restricted.
- Files computed with **NTv3**, listed in `NOTICE-NTv3.md`, are Output under InstaDeep's licence for the model:
  non-commercial use only.
- `data/cerberus_targets_human.txt` is Calico's Cerberus track table from calico/baskerville, under the Apache
  License 2.0 (`licenses/baskerville-Apache-2.0.txt`).

The CRISPRi screen tables and the other inputs keep their sources' terms ([docs/data.md](docs/data.md)); please
cite the original studies.

## Citation

If you use E2GScore or E2GMap, please cite the preprint:

> Caleb The-Tjoean, Hamid Alinejad-Rokny, Irina Voineagu. Benchmarking sequence-to-function models and mapping
> enhancer–gene interactions with E2GScore. bioRxiv 2026.11.24.769033; doi:
> [https://doi.org/10.64898/2026.11.24.769033](https://doi.org/10.64898/2026.11.24.769033)

For the protocol benchmark, please also cite the workshop paper:

> Caleb The-Tjoean, Hamid Alinejad-Rokny, Irina Voineagu. Benchmarking the Protocol, Not Just the Model: Failure Modes
> in Zero-Shot Enhancer–Gene Linking. ICBINB-BIO Workshop at NeurIPS 2026.
> [OpenReview](https://openreview.net/forum?id=xcyw2PR0ZJ)

```bibtex
@article{thetjoean2026e2gscore,
  title   = {Benchmarking sequence-to-function models and mapping enhancer--gene interactions with {E2GScore}},
  author  = {The-Tjoean, Caleb and Alinejad-Rokny, Hamid and Voineagu, Irina},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.11.24.769033},
  url     = {https://doi.org/10.64898/2026.11.24.769033}
}

@inproceedings{thetjoean2026protocol,
  title     = {Benchmarking the Protocol, Not Just the Model: Failure Modes in
               Zero-Shot Enhancer--Gene Linking},
  author    = {The-Tjoean, Caleb and Alinejad-Rokny, Hamid and Voineagu, Irina},
  booktitle = {ICBINB-BIO Workshop at NeurIPS},
  year      = {2026},
  url       = {https://openreview.net/forum?id=xcyw2PR0ZJ}
}
```
