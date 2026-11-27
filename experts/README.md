# Expert models, refit with hold-one-chromosome-out cross-validation

The published enhancer–gene predictors the preprint compares the sequence models against, ENCODE-rE2G and EGrf, each
refit on its own screen with hold-one-chromosome-out cross-validation (HOCO-CV: train on 22 chromosomes, predict the
held-out one, for each of the 23). Their authors evaluated them differently (Green et al. used random gene and
enhancer folds, and ENCODE applied its K562-trained ENCODE-rE2G to astrocytes without retraining), so their published
predictions are not directly comparable with the other methods.

```bash
python3.12 -m venv .venv-experts && . .venv-experts/bin/activate    # any Python 3.9-3.12
pip install -r experts/requirements.txt
bash experts/run_all.sh        # CPU only: about 20 CPU-minutes, spread over the cores (a few minutes on 8)
```

`experts/comparators/train.py` writes the out-of-fold predictions, `experts/comparators/results/predictions_<stem>.tsv`.
`experts/comparators/export_scores.py --check` turns them into one score table per model and screen,
`experts/comparators/results/<stem>-<model>-hoco.scores.tsv.gz`, and compares each with the shipped table of the same
name in `scores/preprint/experts/`, the tables the preprint uses. Everything they read is shipped: no download.

## The screens

| stem | screen | table | pairs | positives |
|---|---|---|---:|---:|
| `k562` | K562 (Gschwind et al.), `gschwind` | `inputs/gschwind.full10356.hg38.tsv.gz` | 10,356 | 471 |
| `nha` | primary astrocytes (NHA; Green et al.), `green` | `inputs/green.hg38.tsv.gz` | 2,307 | 133 |

The stem names a screen's feature table and score tables. The labels are the screens' own (`significant`); the K562
table keeps the 3 pairs whose genes GENCODE v50 lacks, which `inputs/gschwind.hg38.tsv.gz` drops (docs/data.md).

## Evaluate the score tables

`scripts/evaluate.py` evaluates them like any score table, for instance next to ABC:

```bash
python3 scripts/evaluate.py --screen gschwind experts/comparators/results/k562-*-hoco.scores.tsv.gz \
    scores/preprint/experts/unified-t1-BASE-abcfulco-full10356.scores.tsv.gz
python3 scripts/evaluate.py --screen green experts/comparators/results/nha-*-hoco.scores.tsv.gz \
    scores/preprint/experts/green-base-abc.scores.tsv.gz
```

It scores the pairs of the screen's table in `inputs/` (10,353 for K562), bins them by that table's TSS distance and
draws its own bootstrap, so its rows are close to the preprint's but not the same. A pair a model cannot score has
`in_window` false and score 0: on all pairs it ranks last, and the `common-reachable` support leaves it out (the 405
astrocyte pairs rE2G-DNase cannot score, item 2).

## The refit against the shipped tables

EGrf and EGrf-extended refit to identical scores. ENCODE-rE2G's unregularised logistic fit is ill-conditioned, so its
refit moves with the BLAS library, the CPU kernel and the thread count; `train.py` runs BLAS on one thread, so that a
refit repeats exactly on one machine. With the pinned wheels on one x86-64 CPU, rE2G-extended moved by up to 0.029
per pair (the K562 auPRC in the fourth decimal) and rE2G-DNase by up to 7.6e-4; `--check` accepts up to 0.05 and 0.002
(`DRIFT` in `export_scores.py`), and identical genes, enhancers, row order and `in_window` throughout.

## The models

| model | learner | inputs | screens |
|---|---|---|---|
| **rE2G-DNase** | logistic regression on log(\|x\| + 0.01), no regularisation | 8 features from DNase-seq and averaged Hi-C | K562, astrocytes |
| **rE2G-extended** | same | 44 features, adding K562 H3K27ac, Hi-C, ChIA-PET, CTCF, EP300 and others | K562 |
| **EGrf** | random forest, 1,000 trees | 7 features: H3K4me3, H3K27ac, ATAC-seq (DNase-seq in K562), distance, nearest gene, TSSs in between, gene stability | K562, astrocytes |
| **EGrf-extended** | same | EGrf + K562 Hi-C contact, EP300 and promoter activity (10) | K562 |
| **ABC** | none: the published ABC score | activity × contact | K562, astrocytes |

ENCODE-rE2G uses the settings of its release used by Gschwind et al. (EngreitzLab/ENCODE_rE2G v1.0.0). EGrf uses
Green et al.'s features and forest size. The feature lists and learners are in `experts/comparators/models.py`.

1. **rE2G is refit from the public feature tables.** The K562 features are those in karbalayghareh/ENCODE-E2G,
   preprocessed as ENCODE-rE2G's own code does (`experts/comparators/prepare_inputs.py`). rE2G-extended runs 44 of
   its 45 features: `numCandidateEnhGene` is missing from the public extended table.
2. **rE2G on astrocytes is trained on the astrocyte screen.** Its 8 features come from ENCODE's own rE2G run on
   astrocytes (ENCFF440FMQ). 405 of the 2,307 pairs (11 positives) have no ENCODE element at the enhancer; they are
   not used in training and score 0, as they do in ENCODE's own predictions.
3. **EGrf's hyperparameters.** Green et al. tuned mtry and the split rule with caret's default ranger grid (minimum
   node size fixed at 1) and did not publish the chosen values; the refit uses randomForest's default
   mtry = floor(sqrt(p)) (2 of EGrf's 7 features, 3 of EGrf-extended's 10) and a minimum leaf size of 1.
4. **ABC is two different variants, and is not refit.** On K562 it is the ABC score of ENCODE-rE2G's feature table;
   on astrocytes it is ENCODE's DNase-only, averaged-Hi-C ABC for astrocytes (0 where ENCODE has no element). It is
   the `ABC` column of the feature tables, which the score tables `unified-t1-BASE-abcfulco-full10356`,
   `unified-t1-BASE-abcfulco` (the 10,353 pairs) and `green-base-abc` in `scores/preprint/experts/` hold unchanged.
5. **The authors' own predictions are kept for reference**: the `published:<model>` columns of the feature tables
   (made with other cross-validation schemes; ENCODE's astrocyte rE2G-DNase is trained on K562).

## Add a screen or a model

- **A screen.** Its pair table goes in `inputs/` (docs/extending.md#add-a-screen) and its stem in `SCREENS`
  (`experts/e2g/screens.py`). Its feature table, `experts/comparators/inputs/<stem>.tsv.gz`, holds `pair_id`
  (`<gene_id>|<enhancer_id>`) and every input column of its models, one row per pair in the screen's order, NaN for
  a missing input. List its models in `MODELS` (`experts/comparators/models.py`). The refit and its score tables key
  genes on `gene_id`, as `scripts/evaluate.py` does for `gschwind` and `green`. For a screen it keys on gene symbols
  (`flowfish-plus`, `fulco2019`), build `pair_id` from `gene_symbol` (in `load_screen` and in the feature table) and
  write `gene_symbol` in `score_table`.
- **A model.** A learner, `learn(X_train, y_train, X_test)` returning one score per test pair, and its input columns,
  in `MODELS`. Its tables take the name `TAGS` in `export_scores.py` gives it, else its own name in lower case.

## Where the inputs come from

`experts/e2g/sources.py` pins every public file the feature tables are built from to a commit and a SHA-256
checksum, and `fetch(name)` downloads it once into `experts/sources/` and refuses a file whose checksum differs.
`python3 experts/comparators/prepare_inputs.py` rebuilds both feature tables from these files and compares them with
the shipped ones (`--out DIR` also writes them).

- ENCODE-rE2G's K562 CRISPRi feature tables and TSS annotation: karbalayghareh/ENCODE-E2G.
- EGrf's K562 and astrocyte feature tables with Green et al.'s EGrf predictions, ENCODE's astrocyte rE2G predictions
  (ENCFF440FMQ) overlapped with the screen's enhancers, and the ENCODE-rE2G K562 predictions of Gschwind et al.'s
  preprint: Green et al. (2026), Voineagulab/astrocyte_crispri. Please cite Green et al. when you use them.
