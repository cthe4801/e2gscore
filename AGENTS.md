# AGENTS.md

Compact instructions for coding agents. Humans: start with [README.md](README.md). This version (tag `preprint-v1`)
accompanies the preprint (doi:10.64898/2026.11.24.769033); the workshop paper's code, with
`scripts/reproduce_paper.py`, is tag `icbinb-bio-2026`. The published map is browsable at https://e2gscore.com.

Run every command from the repository root. All commands are non-interactive and exit non-zero on failure. They
write only where `--out`, `--out-dir`, `--manifest`, `--json`, `--prefix`, `--root` or `--ism-draws` point, with
these exceptions: scoring downloads model weights to the Hugging Face cache and writes the genome's index beside the
FASTA; `bash experts/run_all.sh` writes `experts/comparators/results/` and the expert input builder downloads into
`experts/sources/` (both git-ignored); `scripts/baselines/score_baselines.py` and `scripts/make_parameters_doc.py`
without `--check` rewrite `scores/baselines/` and `docs/parameters.md`.

## Commands

| task | command | environment | time |
|---|---|---|---|
| score a gene's enhancers by name, with no configuration | `pip install e2gscore`, then `e2gscore predict-links ALB -c liver --out links.tsv`, or `import e2gscore as e2g; e2g.predict_links("ALB", "liver")`; the first call sets the model up ([docs/quickstart.md](docs/quickstart.md); the package's layout: [docs/package.md](docs/package.md)) | the package's own | a minute |
| check the install | `python3 tests/run_all.py` (the self-test and every `tests/test_*.py`, one line each; last line `N passed, M skipped, K failed`, exit 1 on a failure; a test whose package or weights are missing is skipped with the reason; `python3 tests/run_all.py NAME` runs the tests whose names contain NAME) | each one you installed | base: 2 min |
| run one test alone, with its whole output | `python3 score.py --self-test` (last line `self-test: 493 passed, 0 failed`; any count passes with `0 failed`) or `python3 tests/test_<name>.py` | the test's | seconds to minutes |
| check a backend, a fast path or the map on real weights | `python3 tests/weights/check_<name>.py` (`cerberus_backend`, `ntv3_backend`, `ism_fast_ntv3`, `fast_paths`, `map_mode`; each docstring gives its command) | the model's | minutes to an hour |
| resolve a protocol | `python3 score.py --config <cfg> [--set k=v ...] --print-config` (JSON on stdout; key `config` holds the 43 settings) | base | 1 s |
| run a protocol without weights or genome | `python3 score.py --config configs/unified-t1-backbone-enformer.yaml --backend synthetic --out t.tsv` (12 toy pairs on a stand-in model; the rows carry the config's `screen` name but are not its pairs) | base | 1 s |
| evaluate score tables | `python3 scripts/evaluate.py <table> [<table> ...] [--screen S] [--column <col> ...] [--boot N] [--json out.json]` (any registered screen: the tables' `screen` column picks it) | base | seconds |
| compare a re-run with its shipped table | `python3 scripts/compare_scores.py <new> <shipped> [--rtol 2e-3]` (pairs matched on gene and enhancer; PASS within `--rtol`, 1e-3 by default; a CPU re-run of a GPU table may need 2e-3) | base | seconds |
| score pairs | `python3 score.py --config <cfg> [--set k=v ...] --fasta hg38.fa --out scores.tsv --manifest run.json` | one model | minutes to hours |
| score a few genes | add `--only-genes ENSG...,ENSG...` (the screen's gene keys: gene symbols on `fulco2019` and `flowfish-plus`); add `--device cpu` without a GPU | one model | Enformer: under a minute a gene on 8 cores; AlphaGenome 1: about 45 CPU-minutes and 40 GB a gene |
| re-run a ledger row | `python3 score.py --config <config> [--set <override> ...] [--anchors <anchors>] [the note's flags] --fasta hg38.fa --out <name>.scores.tsv` (outside `scores/`: the shipped table is the reference) | one model | as scoring |
| check a new screen's table | `python3 scripts/check_screen.py --table <table> [--key gene_symbol]`; register it in an add-on, then pass `--addon <module>` ([docs/extending.md](docs/extending.md#add-a-screen)) | base | seconds |
| check a new model's adapter | `python3 scripts/check_backend.py --addon <module> --config <cfg> --set model=<name> --gene <id> [--fasta hg38.fa]`; the worked example is `tests/test_example_backend.py` ([docs/extending.md](docs/extending.md#add-a-model)) | the model's | minutes |
| refit the expert models and check their score tables | `bash experts/run_all.sh` | experts | about 20 CPU-minutes |
| AlphaGenome 2 scores | `python3 scripts/alphagenome2/fetch.py --out ag2`, then `python3 scripts/alphagenome2/score_table.py --fetched ag2 --screen gschwind` (writes `ag2_scores_k562.scores.tsv.gz`; `--split`: one table per readout for `scripts/evaluate.py`) | AlphaGenome 2 | hours (API) |
| genome-wide map | see `e2gmap/README.md` | E2GMap | GPU days |
| regenerate the baselines | `python3 scripts/baselines/score_baselines.py --check` | base | seconds |
| rebuild and check an input table | `python3 scripts/build_gschwind_full_table.py --check`; the other builders likewise (each docstring gives its sources) | base; pandas for the two TSS-rule builders | seconds to a minute |
| check the parameter reference | `python3 scripts/make_parameters_doc.py --check` (without `--check` it rewrites `docs/parameters.md`, after a change to `PARAMS` or to an add-on) | base | 1 s |

Environments, one virtual environment each, never combined:

| name | install | Python | notes |
|---|---|---|---|
| base | `pip install -r requirements-base.txt` | 3.8 or newer | numpy and PyYAML only |
| Enformer | `pip install -r requirements-enformer.txt` | tested on 3.9 (torch 2.7.1 needs 3.9 to 3.13) | weights download automatically |
| Borzoi, Flashzoi | `pip install -r requirements-borzoi.txt` | tested on 3.9 (torch 2.7.1 needs 3.9 to 3.13) | weights download automatically |
| Cerberus | `requirements-cerberus.txt` (read its header: torch, mamba-ssm and baskerville install separately) | 3.13 | NVIDIA GPU; `CERBERUS_WEIGHTS`, `TRITON_F32_DEFAULT=ieee` |
| NTv3 | `pip install -r requirements-ntv3.txt` | 3.10 or newer | gated weights: `python3 scripts/fetch_ntv3.py --root <dir>`, then `NTV3_WEIGHTS=<dir>`; a soft-masked FASTA |
| AlphaGenome | `pip install -r requirements-alphagenome.txt` | 3.12 or newer | `ALPHAGENOME_PT_WEIGHTS=/path/to/alphagenome.pth` (`requirements-alphagenome.txt` says how to make it) |
| E2GMap | `pip install -r e2gmap/requirements.txt` | 3.12 or newer | the AlphaGenome environment plus pandas, h5py, zarr and pyarrow; also runs `tests/test_map_mode.py` |
| AlphaGenome 2 | `pip install -r scripts/alphagenome2/requirements.txt` | 3.10 or newer | `ALPHAGENOME_API_KEY`; no GPU |
| experts | `pip install -r experts/requirements.txt` | 3.9 to 3.12 | CPU only |

Scoring also needs the hg38 genome as an uncompressed FASTA (`--fasta`); its index is created on first use.

## How the pieces fit

- A **protocol** is 43 settings. A file in `configs/` (workshop paper) or `configs/preprint/` sets them;
  `--set key=value` overrides one. The schema (`PARAMS` in `score_eg.py`, extended by the add-ons `score.py` loads
  from `addons/` and by any `--addon MODULE`) is the source of truth, and `docs/parameters.md` lists every setting
  and value. To change a protocol, use a config or `--set`; do not edit `score_eg.py`. Run everything through
  `score.py`: for a config that uses no add-on it is the same computation as `score_eg.py`, except that it caches
  in-silico mutagenesis (`--full-ism` turns that off).
- `--set key=null` restores a setting's default, except `normalise` and `tta`, where null is refused (write `none`).
  An invalid combination raises `ConfigError` with the reason.
- **`reproducing.tsv`** (tab-separated; columns `result`, `config`, `overrides`, `anchors`, `figures`, `note`,
  `paper`) maps each table in `scores/` to its command (above). `paper` is `icbinb` (workshop paper), `preprint` or
  `both`. The note names the run's flags (`--free-mean-subtract`, which implies `--free-grid`; `--cached-ism`;
  `--ism-draws`), and the anchors column is part of the recipe. An ISM row whose note lacks `--cached-ism`
  was run with the full loop: add `--full-ism` to repeat it exactly. `(derived)` rows come from
  `scripts/ism_statistic_tables.py`, `(baseline)` rows from `scripts/baselines/score_baselines.py`; a preprint table
  derived from a run says how in its note (`run: ...; then: ...`), as do the tables that are not E2GScore runs
  (`(not an E2GScore run)`: the expert models and AlphaGenome 2). Details: `docs/rerun.md`.
- A **score table** is a TSV, one row per enhancer–gene pair, with the columns `screen`, `gene`, `enhancer`,
  `chrom`, `start`, `end`, `distance_to_tss`, `in_window` and `score`, plus `score__*` and `nu_*` columns from
  `--free-grid`. Some reproduction tables have no `in_window`; the expert models' refits (`*-hoco`) have only
  `gene`, `enhancer`, `score` and `in_window` (evaluate them with `--screen`); the AlphaGenome 2 tables have a score
  column and an `in_window_<column>` per readout and no `screen` column (evaluate one with `--column`, and the
  astrocyte table also with `--screen green`). A table an E2GScore run produced has `<name>.manifest.json` beside it
  (`<name>` is the table's file name without `.scores.tsv.gz`) with the protocol its run recorded, unless its note
  says it has none.
- `scripts/evaluate.py` evaluates tables of any registered screen: the tables' `screen` column (or `--screen`)
  picks the screen's pair table, which supplies labels and distances; a TSS-rule screen (`gschwind-mane`, ...) is
  evaluated on its screen's pairs and bins. It scores the pairs every table holds, plain or gzipped.
- `e2gmap/` is the genome-wide map pipeline; `experts/` refits the expert models; `scripts/alphagenome2/` fetches
  AlphaGenome 2 scores through DeepMind's API. New screens, cell types, models and methods are add-ons:
  `docs/extending.md`.

## Rules

- **Row order.** A table's rows follow its screen table: grouped by gene, genes in the order of their first row,
  each gene's pairs in table order. Join tables on (`gene`, `enhancer`), never by row. Merge the parts of a
  `--shard I/N` run with `scripts/merge_shards.py`, never by concatenation: the merge rebuilds the table an
  unsharded run writes, byte for byte.
- Keep the files in `scores/`, `inputs/` and `data/` unchanged: they are the reference a re-run is compared with.
  Write re-runs elsewhere; `--out` writes plain TSV whatever the file's name.
- Never install two model requirement files into one environment: their pinned dependencies conflict.
- Re-runs are not bit for bit. Two CPU forward passes of the same input can differ slightly (Enformer: up to about
  7e-6 of the readout in the runs measured). A re-run agrees with the shipped tables to about 1e-3 relative (up to
  1.7e-3 in the CPU re-runs checked): the tables were computed on GPUs, whose backward passes are not deterministic.
- AlphaGenome 1 input gradients peak at about 42 GiB of GPU memory (`score.py --lean-alphagenome` fits an 8 GB card).
- The genome and model weights are never part of the repository; do not add them.
- A new script under `scripts/` gets a row in `scripts/README.md` (`tests/test_release_consistency.py` checks it),
  and a change to `PARAMS` or to an add-on's settings a rerun of `scripts/make_parameters_doc.py` (`--check` checks
  it).
- Files listed in `NOTICE-AlphaGenome.md` are under the AlphaGenome Output Terms of Use: non-commercial use only,
  and training machine-learning models on them is restricted. Files listed in `NOTICE-NTv3.md` are NTv3 Output
  under InstaDeep's licence: non-commercial use only. Never release either under terms that conflict with these,
  such as CC BY or CC0.

## More

[docs/parameters.md](docs/parameters.md) · [docs/scoring.md](docs/scoring.md) · [docs/rerun.md](docs/rerun.md) ·
[docs/extending.md](docs/extending.md) · [docs/baselines.md](docs/baselines.md) · [docs/data.md](docs/data.md) ·
[tests/README.md](tests/README.md) · [scripts/README.md](scripts/README.md)
