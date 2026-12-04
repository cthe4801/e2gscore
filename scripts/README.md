# scripts/

Run every script from the repository root; each one's docstring gives its command line. Every script under
`scripts/` has a row here (`tests/test_release_consistency.py` checks it).

**Evaluate and check** (CPU, base environment unless stated)

| script | what it does |
|---|---|
| `evaluate.py` | auPRC with block-bootstrap intervals and paired differences for score tables of any registered screen (the tables' `screen` column, or `--screen`) |
| `compare_scores.py` | a re-run against its shipped table, pair by pair (any model) |
| `check_screen.py` | a new screen's pair table against what the engine and `evaluate.py` read, before any model run |
| `check_backend.py` | a model adapter against the engine's contract on one gene (the model's environment) |
| `make_parameters_doc.py` | writes `docs/parameters.md` from the parameter schema; `--check` after a change to `PARAMS` or to the add-ons |

**Derive a table from a run** (CPU)

| script | what it does |
|---|---|
| `merge_shards.py` | one table from the parts of a `--shard I/N` run, in the order an unsharded run writes |
| `ism_statistic_tables.py` | an ISM run's stored draws (`--ism-draws`) reduced to any ISM statistic |
| `ism_strand_auto.py` | the same at `--strand-mask auto` (each gene's own strand) by default, with the checks of two seeded runs (the `STAT-A` and `STAT10A` tables) |
| `promoters_only.py` | a CAGE@every TSS table read at promoters only (the `-promoters` tables) |

**Models outside the engine**

| script | what it does |
|---|---|
| `alphagenome2/fetch.py`, `alphagenome2/score_table.py` | AlphaGenome 2 through DeepMind's API: input gradients per gene, then per-pair scores (`--split`: one table per readout for `evaluate.py`) |
| `fetch_ntv3.py` | download NTv3's pinned, gated weights |

**Build the inputs** from public sources (the outputs ship in `inputs/` and `data/`). CPU, base environment; the
two TSS-rule table builders also need pandas. Each docstring gives its sources; `--check` rebuilds the shipped file
in memory and compares, and writing needs `--out`.

| script | what it does |
|---|---|
| `build_gschwind_full_table.py` | the K562 benchmark, all 10,356 pairs |
| `build_green_table.py` | the astrocyte benchmark, 2,307 pairs |
| `build_screen_mane_table.py` | a screen with its TSS moved to the MANE Select TSS |
| `build_screen_tss_variant_table.py` | a screen with its TSS moved to the GENCODE 5' end or the RefSeq collapsed TSS |
| `build_screen_tss_sets.py` | the GENCODE v50 TSS sets of `readout_tss_set: protein-coding`, for any screen keyed on `gene_id` |
| `make_reference_doc.py` | `docs/reference.md`, from the Python package's docstrings |
| `make_settings_table.py` | what `e2g.help()` says about each setting, from `docs/parameters.md`; `--check` after a change to that page |
| `build_gene_table.py` | the Python package's genes, their names and exons (`e2gscore/data/`) |
| `build_ccre_table.py` | the Python package's cCREs, `e2gscore/data/ccres.npz`, from ENCODE's registry; `--check` compares them |
| `build_genome_tss_sets.py`, `build_v50_canonical_tss.py` | the map's genome-wide TSS sets and one TSS per gene |
| `builder_lib.py` | `--check` and `--out` of the input builders (standard library) |
| `tss_piece_cache.py`, `tss_piece_measured.py`, `tss_piece_anchors.py` (rule in `tss_piece_lib.py`) | each gene's major TSS (`data/anchors/`) by predicted CAGE (the model's weights; a GPU for whole screens) or measured FANTOM5 CAGE (no model); the two benchmark screens only |
| `baselines/` | ABC, ABC* and distance ([docs/baselines.md](../docs/baselines.md)) |

`data/enformer_major_tss.{fulco,gasperini}.tsv.gz`, the workshop paper's Enformer major-TSS anchors, are fixed
inputs: computed once with Enformer by the rule in their header (GENCODE v32 candidate TSSs; K562 CAGE tracks 4828
and 5111 summed over the 3 central output bins; Gasperini in fp16).

**Major-TSS anchors** (`data/anchors/`). K and N are a model's K562 and astrocyte CAGE configs at the MANE TSS:
`configs/preprint/{gschwind,green}-t1-enf-cage-mane.yaml` (Enformer), `gschwind-t1-brz-cage-mane-none-rafter.yaml`
and `green-t1-brz-cage-mane.yaml` (Borzoi), `{gschwind,green}-t1-ag-cage-mane.yaml` (AlphaGenome).

```bash
# measured FANTOM5 CAGE: no model, base environment, under a minute
python3 scripts/tss_piece_cache.py --k562-config K --nha-config N --spans-only --out cache/shard0.tsv
python3 scripts/tss_piece_measured.py --cache-dir cache --ctss-dir fantom5_ctss --out measured.tsv.gz
python3 scripts/tss_piece_anchors.py --source measured --cache-dir cache --measured measured.tsv.gz \
    --k562-config K --nha-config N --check                    # or --out-dir DIR
# predicted CAGE: the model's environment and weights, a GPU for whole screens (--shard I/N per job)
python3 scripts/tss_piece_cache.py --k562-config K --nha-config N --fasta hg38.fa --out cache/shard0.tsv
python3 scripts/tss_piece_anchors.py --source predicted --cache-dir cache --k562-config K --nha-config N \
    --out-dir DIR
```

`fantom5_ctss/` holds the ten FANTOM5 CTSS files whose URLs `tss_piece_lib.py` lists. The checks of a backend on its
real weights are in `tests/weights/` ([tests/README.md](../tests/README.md)).
