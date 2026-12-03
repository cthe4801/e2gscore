# Re-running an experiment

For every result of the two papers this repository gives the per-pair scores (`scores/`), the configuration that
produced them, and the code to re-run and evaluate them; it does not draw the papers' figures or compute their
tables. The ledger, [`reproducing.tsv`](../reproducing.tsv), maps every score table to its recipe.

## The ledger

Tab-separated, one row per score table in `scores/`:

| column | meaning |
|---|---|
| `result` | the score table |
| `config` | its protocol file (`configs/` for the workshop paper, `configs/preprint/` for the preprint), or `(derived)`, `(baseline)` or `(not an E2GScore run)` |
| `overrides` | settings passed as `--set key=value` |
| `anchors` | a major-TSS table in `data/`, passed as `--anchors`: part of the recipe, since without it the engine picks another TSS |
| `figures` | the figures and tables that use the table |
| `note` | the run's flags and, for a table that is not one run, how it was made |
| `paper` | `icbinb` (the workshop paper), `preprint` or `both` |

## From a row to a command

The row

```
scores/unified-t1/unified-t1-N1-enformer-single-tss-agnostic.scores.tsv.gz  configs/unified-t1-backbone-enformer.yaml  anchor=single-tss cell_type=all
```

whose note ends `run with --free-mean-subtract (implies --free-grid)`, is the command

```bash
python3 score.py --config configs/unified-t1-backbone-enformer.yaml --set anchor=single-tss --set cell_type=all \
    --free-mean-subtract --fasta hg38.fa --out N1.scores.tsv --manifest N1.manifest.json
```

The workshop paper's cell-type comparison is that one override, `--set cell_type=all`, on an unchanged config. With
no model or genome, `--print-config` shows the settings the row resolves to:

```bash
python3 score.py --config configs/unified-t1-backbone-enformer.yaml --set anchor=single-tss --set cell_type=all \
    --print-config
```

The flags a note names:

| flag | what it adds |
|---|---|
| `--free-grid` | the `score__*` and `nu_*` columns: the same maps reduced with other pooling kernels and normalisations |
| `--free-mean-subtract` | implies `--free-grid` and splits its columns by `mean_subtract` (`-ms0`, `-ms1`); where several maps are merged after the absolute value (`replicate_abs_order` or `tta_abs_order: after`) it also moves `score` in its last bits, so an exact rebuild of such a table needs it |
| `--cached-ism` | nothing: in-silico mutagenesis is cached by default now ([scoring.md](scoring.md#cached-in-silico-mutagenesis-and-lean-alphagenome-gradients)). An ISM row whose note lacks it was run with the full loop: add `--full-ism` to repeat it that way |
| `--ism-draws` | keeps an ISM run's draws, from which a derived table is reduced |

Write a re-run outside `scores/`: `--out` writes plain TSV whatever the file's name, and the shipped table is what
the re-run is compared with. A full run wants a GPU; `--only-genes` re-runs a few genes on the CPU, and
`scripts/compare_scores.py` matches their rows to the shipped table's:

```bash
python3 score.py --config configs/unified-t1-backbone-enformer.yaml --set anchor=single-tss --set cell_type=all \
    --free-mean-subtract --only-genes ENSG00000023516 --device cpu --fasta hg38.fa --out N1_one_gene.tsv
python3 scripts/compare_scores.py N1_one_gene.tsv \
    scores/unified-t1/unified-t1-N1-enformer-single-tss-agnostic.scores.tsv.gz --rtol 2e-3
```

A CPU re-run agrees with tables computed on GPUs to about 1e-3 relative, not bit for bit: from 4e-4 to 1.7e-3 in
four Enformer re-runs of one or two genes, 1.7e-3 on this one, hence `--rtol 2e-3`
([scoring.md](scoring.md#determinism)).

## Rows that are not one run

- **`(derived)`**: an ISM table at another `ism_statistic`, reduced by `scripts/ism_statistic_tables.py` from the
  stored draws of the run its note names. An ISM run reduces its draws to one statistic; `--ism-draws` keeps them, so
  every other statistic and the strand slice (`--strand-mask auto`) need no further model call. The workshop
  paper's matched ISM protocol reads `log_abs_diff`, the mean over shuffles of |log2 u_wt − log2 u_mut|.
- **A preprint table derived from a run** gives every step in its note (`run: ...; then: ...`):
  `scripts/ism_strand_auto.py` for the `STAT-A` and `STAT10A` tables, `scripts/promoters_only.py` for the
  `-promoters` tables (a `STAT-A` table read at promoters takes both, in that order), and
  `scripts/ism_statistic_tables.py` for the Linder et al. (2025) `signed` and `abs-signed` tables.
- **`(baseline)`**: ABC, ABC*, their numerators and distance, from `scripts/baselines/score_baselines.py`
  ([baselines.md](baselines.md)).
- **`(not an E2GScore run)`**: the expert models, refit by `bash experts/run_all.sh`, which writes their score tables
  into `experts/comparators/results/` and compares them with `scores/preprint/experts/`, and the ABC columns of their
  feature tables ([experts/README.md](../experts/README.md)); and AlphaGenome 2, through DeepMind's API
  (`scripts/alphagenome2/`).

A note can also say how the preprint reads a table, for example `the preprint reads it at normalise none: ...`, the
columns it combines.

## What a manifest records

A table an E2GScore run produced has `<name>.manifest.json` beside it (`<name>` is the table's file name without
`.scores.tsv.gz`), unless its note says it has none: the config and overrides, the settings they resolve to, the
table's pair counts and, where the run recorded them, path-free facts about the backend (weights, precision, device)
and the frame guard's certificate. The ledger row is the recipe; the manifest records what the run recorded. Every
row's config and overrides resolve, as `score.py --print-config` resolves them, to the settings its manifest records.
A manifest without `readout_tss_set` means its default, `gencode-all`; where a manifest records anything else, the
row's note says so. `--print-config` does not open the anchors file, and the shipped manifests do not name it: the
anchors column is the recipe, and a run checks the file's provenance line against the config (model, GENCODE release,
assay and cell type) when it loads the screen. `python3 tests/test_release_consistency.py` checks every row.

## Evaluating

`scripts/evaluate.py` evaluates any score tables on their screen
([README](../README.md#evaluate-the-shipped-score-tables)). Its statistics are a quick comparison, not the papers':
it scores the pairs every table holds, bins by the screen's own TSS and draws 2,000 replicates. The papers use
tie-aware average precision, 10,000 paired bootstrap replicates over the connected components of the gene–enhancer
graph (seed 20260816) and Benjamini–Hochberg within each family of comparisons; the preprint scores every tested pair
of a screen (a pair a table lacks scores 0) and bins by the MANE Select TSS. The docstring of `scripts/evaluate.py`
lists the differences.

## Where the workshop paper's failure modes sit in the ledger

| failure mode | configs and tables |
|---|---|
| **Reachability conflation** | the same scores ranked on all pairs, on the pairs every model can reach (`common-reachable`) and on each model's own receptive field (`rf-*`): `scripts/evaluate.py` prints every support side by side |
| **Model–protocol entanglement** | the reproduction families (`configs/avsec2021-*`, `linder2025-*`, `avsec2026-*`), each mimicking one paper's own protocol, against `configs/unified-t1-*`, which holds every setting fixed across the three models |
| **Cross-gene scale miscalibration** | gene-readout normalisation (`log_scalar`) and gradient-map normalisation (`normalise`), e.g. `unified-t1-N4-*` and `unified-t1-S2n-*` against the matched arms |
| **Cell-type mismatch** | `cell_type` `k562` (the benchmark's own cell type) against `all` (every CAGE sample the model predicts) and the random non-K562 draws `rand2-s*` / `rand1-s*` |

## What is not in this repository

- **The map's per-gene files** (about 820 GB compressed), behind the map's numbers: `e2gmap/` builds them
  ([e2gmap/README.md](../e2gmap/README.md)).
- **AlphaGenome 2's per-gene API outputs** (about 18 GB): `scripts/alphagenome2/fetch.py` fetches them with an API
  key. The shipped AlphaGenome 2 tables cover the two benchmark screens; other benchmarks of the preprint's
  AlphaGenome 2 comparison need inputs this repository does not hold.
- **Measured expression**, which the expression-prediction comparison of the preprint reads; the astrocyte RNA-seq
  of Green et al. is not redistributed here.
- **ISM draws** (tens of MB per run): re-run the ISM config with `--ism-draws`.
- **The matched pair sets** of the preprint's matched comparison; its score columns are those of shipped tables.
- **Run logs**: GPU-hours, run times and speed-ups.
- **The genome and model weights** ([scoring.md](scoring.md)).
