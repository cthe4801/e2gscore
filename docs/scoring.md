# Running the models

Score from sequence with any config:

```bash
python3 score.py --config configs/<name>.yaml [--set key=value ...] \
    --fasta /path/to/hg38.fa --out scores.tsv --manifest manifest.json
```

`score.py` is `score_eg.py` with the add-ons in `addons/` registered: the models, screens, track sets and readout
of the preprint. For a config that uses none of them the two are the same computation, except that `score.py` caches
in-silico mutagenesis ([below](#cached-in-silico-mutagenesis-and-lean-alphagenome-gradients)), so the workshop paper's
commands below (`python3 score_eg.py ...`) run unchanged under either. To add a screen, a cell type, a model or a
method, see [extending.md](extending.md).

| option | what it does |
|---|---|
| `--config FILE` | the protocol, YAML or JSON ([parameters](parameters.md)) |
| `--set KEY=VALUE` | override one setting, validated as a config value is; repeatable |
| `--fasta FILE` | the uncompressed hg38 FASTA, indexed on first use |
| `--out FILE`, `--manifest FILE` | the score table (default: stdout) and the run's manifest; a folder that does not exist is refused before the run, as for `--ism-draws` |
| `--device DEV` | `cuda` (default), `cuda:1`, ... or `cpu` |
| `--print-config` | resolve and validate the protocol, print it as JSON, score nothing |
| `--self-test` | the engine's numerical identities, without data, weights or GPU |
| `--backend synthetic` | the protocol on a stand-in model and a toy cohort, without weights or genome ([below](#try-one-gene-first)) |
| `--only-genes K,K` | score only these genes ([below](#try-one-gene-first)) |
| `--shard I/N` | score the genes whose rank modulo N is I; `scripts/merge_shards.py` rebuilds the table ([output](#output)) |
| `--anchors FILE` | each gene's major TSS, precomputed (`data/anchors/`); `reproducing.tsv` names it where a run used one |
| `--free-grid`, `--free-mean-subtract` | also write the `score__*` and `nu_*` columns ([output](#output)) |
| `--ism-draws FILE.npz` | ISM: keep every draw ([below](#in-silico-mutagenesis-runs)) |
| `--full-ism`, `--lean-alphagenome` | `score.py` only: in-silico mutagenesis without its cache, and AlphaGenome 1 gradients in less GPU memory ([below](#cached-in-silico-mutagenesis-and-lean-alphagenome-gradients)) |
| `--addon MODULE` | `score.py` only: register an add-on of your own for this run ([extending.md](extending.md)) |

The manifest records the resolved protocol, the backend's provenance (weights, precision, device) and the frame
guard's certificate.

Install the environment for the model you want and **keep them separate**: the Enformer file pins
`transformers==4.56.2` while `borzoi-pytorch` needs `>=4.57.6`, and installing both leaves Borzoi with the older
`transformers` and raises a torch "Cannot copy out of meta tensor" error that looks like a hardware fault.

| model | requirements file | weights |
|---|---|---|
| Enformer | `requirements-enformer.txt` | automatic, Hugging Face Hub (`EleutherAI/enformer-official-rough`, pinned revision) |
| Borzoi | `requirements-borzoi.txt` | automatic, Hugging Face Hub (`johahi/borzoi-replicate-0..3`, pinned revisions) |
| Flashzoi | `requirements-borzoi.txt` | automatic, Hugging Face Hub (`johahi/flashzoi-replicate-0..3`, pinned revisions) |
| Cerberus | `requirements-cerberus.txt` (NVIDIA GPU) | **manual**: baskerville's `releases/cerberus/download.sh`, then `CERBERUS_WEIGHTS` (see the file) |
| NTv3 | `requirements-ntv3.txt` | **gated**: accept the licence on the Hugging Face Hub, `python3 scripts/fetch_ntv3.py --root <dir>`, then `NTV3_WEIGHTS=<dir>` |
| AlphaGenome 1 | `requirements-alphagenome.txt` (Python 3.12 or newer) | **manual**, see below |
| AlphaGenome 2 | `scripts/alphagenome2/requirements.txt` | none: DeepMind's API with your key (`scripts/alphagenome2/`, not `score.py`) |

The reference genome is never bundled. Download GRCh38 (for example UCSC `hg38.fa.gz`), uncompress it and pass it
with `--fasta`; its index is created on first use.

**AlphaGenome weights.** The reported numbers came from a PyTorch checkpoint converted from DeepMind's official
JAX/Orbax release (`all_folds`) with the port's own converter, pointed at via `ALPHAGENOME_PT_WEIGHTS`. A third-party
mirror of AlphaGenome-PyTorch weights exists and was deliberately not used: the numerical agreement of this backend
was established only against that conversion. Obtaining the weights requires accepting the AlphaGenome Model
Parameters Terms of Use.

```bash
agt convert --input <alphagenome-all-folds> --output alphagenome.pth   # the port's converter
export ALPHAGENOME_PT_WEIGHTS=/path/to/alphagenome.pth
```

AlphaGenome input gradients peak at about 42 GiB of GPU memory; `--lean-alphagenome` (below) fits an 8 GB card. For
AlphaGenome and NTv3, `--print-config`'s `resolved.tracks` are positions in the readout's track set:
`backend_alphagenome.ABSOLUTE_TRACKS` gives AlphaGenome's head indices (CAGE sample k of the `all`, `not-k562` and
`rand1-s*` sets is the head pair k, k + 273), and `backend_ntv3.track_names` NTv3's tracks.

**NTv3 reads soft-masked sequence.** It was trained with lowercase repeat-masked bases as their own tokens, so it
needs a soft-masked FASTA (UCSC's `hg38.fa` is one) and refuses one without lowercase bases.

**AlphaGenome 2** runs on DeepMind's servers, so it is not a backend: `scripts/alphagenome2/fetch.py` requests the
input gradients through the API and scores each element with DeepMind's own `score_enhancers`, and
`scripts/alphagenome2/score_table.py` writes the per-pair table.

## Cached in-silico mutagenesis, and lean AlphaGenome gradients

`score.py` caches in-silico mutagenesis: it encodes the wild type once, and each shuffle re-runs only the part of the
model it can change. A model you add is cached too if its backend defines `encode` and `decode`
([extending.md](extending.md#add-a-model)). The other option, `--lean-alphagenome`, is off by default.

| option | what it changes | measured |
|---|---|---|
| `--lean-alphagenome` | AlphaGenome 1 input gradients computed in phases and tiles (`addons/backend_alphagenome_lean.py`): the chain rule regrouped, the same function of the same weights in fp32 | fits an 8 GB card; on the long genes where the full path offloads to the host, 3.1x faster, scores within 3.7e-6 of the score scale |
| `--full-ism` | in-silico mutagenesis with a whole forward pass for every shuffle, as `score_eg.py` runs it, instead of the cache (`addons/ism_fast.py`, `ism_fast_ntv3.py`, `ism_fast_cerberus.py`) | the same perturbed sequences byte for byte (`tests/test_ism_fast.py`); the cache is 2.1 to 5.2 times faster on an RTX 6000 Ada (Cerberus: 1.6 to 1.7 on a Quadro RTX 4000), with scores within a few parts in 100,000 of the score scale and no pair's rank changed on the samples measured. Cerberus gains least, because its Hydra blocks re-run over the whole window for every shuffle |

`reproducing.tsv` names `--cached-ism` in a table's `note` where the preprint's run used the cache; the other ISM
tables came from the full loop, and `--full-ism` repeats them that way ([rerun.md](rerun.md)).
`tests/weights/check_fast_paths.py` compares either path with the full one on one gene. The counters a manifest keeps
under `runtime.ism_fast` and `runtime.lean_gradients` are those of one process: a merged sharded table's manifest
carries one shard's. On AlphaGenome, the cache keeps each shuffle's readout rows for every track: 8 MiB a track where
a gene's readout spans the whole window, so a wide set such as `cage` at `cell_type: all` across a long gene needs tens
of GiB of host memory: run such an arm with `--full-ism`.

These environment variables change speed or memory, not what is computed:

| variable | default | what it sets |
|---|---|---|
| `SCORE_EG_AG_OFFLOAD` | `skips` | AlphaGenome's host offload: `skips`, `both`, `all`, `none`, or `auto` (per gene: `both` where the decoder span exceeds `SCORE_EG_AG_AUTO_MAX_CROP_BP`); an unrecognised value is refused |
| `SCORE_EG_AG_DECODER_CROP` | `1` | `0` runs AlphaGenome's 1 bp decoder over the whole window instead of the readout span and a 2,048 bp halo |
| `SCORE_EG_AG_GRAD`, `SCORE_EG_AG_LONG_CROP` | `auto`; by card (`lean` on 40-100 GiB, else `offload`) | `--lean-alphagenome`: which genes take the lean path |
| `SCORE_EG_AG_LEAN_*` | sizes in the docstring of `addons/backend_alphagenome_lean.py` | `--lean-alphagenome`: its tiles, halos and query chunk; a halo below the receptive field, or a tile or halo off the 128 bp grid, is refused |
| `SCORE_EG_ISM_BATCH` | from free GPU memory; 1 on the CPU | the cache: perturbed sequences per batch. The default uses most of the GPU's free memory: set `1` on a card that other jobs share |
| `SCORE_EG_ISM_HALO_BP`, `SCORE_EG_ISM_RF_BP`, `SCORE_EG_ISM_DEC_HALO_BP` | `4096`, `1024`, `2048` | the cache: the margins re-encoded and spliced around each edit, and the decoder's halo around the readout span; for a model with a wider receptive field raise `SCORE_EG_ISM_HALO_BP` with `SCORE_EG_ISM_RF_BP`. Settings that would make the scores inexact are refused: `SCORE_EG_ISM_RF_BP` below 640, a `SCORE_EG_ISM_HALO_BP` whose margin beyond the spliced one is under `SCORE_EG_ISM_RF_BP`, and `SCORE_EG_ISM_DEC_HALO_BP` below 128 |
| `SCORE_EG_NTV3_TILE_A` | `65536` | NTv3's encoder tile without gradients |
| `SCORE_EG_NTV3_TILE_C`, `SCORE_EG_NTV3_Q_CHUNK` | by card: `65536` and the whole query on 24 GiB or more, else `16384` and `1024` | NTv3's encoder tile with gradients, and its attention query chunk |
| `EG_GPU_REPLICATE_CACHE` | off | `1` keeps the replicate weights of Borzoi, Flashzoi or Cerberus on the GPU: one more copy of every replicate in device memory (0.69 GB per Borzoi replicate, 553 MB per Cerberus fold) |
| `CERBERUS_GPU_CAP_GIB` | none | a per-process cap on Cerberus's GPU memory |
| `SCORE_EG_PROGRESS_EVERY` | `200` | genes between progress lines |

`SCORE_EG_AG_PRECISION=bf16` runs AlphaGenome in bfloat16, which does change the scores; every shipped AlphaGenome
table is fp32.

## Try one gene first

`--only-genes` takes the screen's gene keys (Ensembl ids; gene symbols on `fulco2019` and `flowfish-plus`) and
scores only those genes' pairs, and `--device cpu` runs without a GPU:

```bash
python3 score_eg.py --config configs/unified-t1-backbone-enformer.yaml \
    --only-genes ENSG00000023516 --device cpu --fasta /path/to/hg38.fa --out one_gene.tsv
```

On the CPU an Enformer gene takes under a minute on 8 cores and about 9 GB of memory, and an AlphaGenome 1 gene
(`configs/preprint/green-t1-ag-cage-mane.yaml --only-genes ENSG00000122861`, with `ALPHAGENOME_PT_WEIGHTS` set)
about 45 CPU-minutes and 40 GB. The rows of `--only-genes` are a full run's rows for those genes, in the same order;
with `--shard I/N` (N > 1) they keep the shard's `_gene_rank`, so `scripts/merge_shards.py` merges them with the
other shards. `scripts/compare_scores.py` compares them with the shipped table's rows for those genes (this gene
differs by 1e-3: [determinism](#determinism)):

```bash
python3 scripts/compare_scores.py one_gene.tsv scores/unified-t1/unified-t1-A1w-enformer-single-tss.scores.tsv.gz \
    --rtol 2e-3
```

`--backend synthetic` runs a protocol with no weights, genome or GPU: a stand-in model, linear in its input, on a
coarsened geometry, scores a built-in cohort of 12 toy pairs in about a second. It shows that a config resolves and
runs end to end. Its rows carry the config's `screen` name but are not that screen's pairs, its geometry is not the
model's, and its model folds track indices modulo 32, so it refuses some stranded track sets that the real model reads
correctly.

## Output

One row per enhancer–gene pair, grouped by gene: genes in the order of their first row in the screen table, each
gene's pairs in table order. `scripts/merge_shards.py` rebuilds that order from the parts of a `--shard I/N` run, so
the merged table is byte for byte the one an unsharded run writes; concatenated shards are not. Join a score table
to its screen, or to another table, on (`gene`, `enhancer`), never by row. Some tables end their lines with CRLF:
read them with a TSV parser.

| column | meaning |
|---|---|
| `screen`, `gene`, `enhancer`, `chrom`, `start`, `end` | the pair: screen name, Ensembl gene id (gene symbol for the screens keyed by symbol), element id and coordinates (hg38) |
| `distance_to_tss` | enhancer midpoint minus the gene's TSS, in bp |
| `in_window` | whether the model's input window reaches the enhancer; pairs it cannot reach score 0 (`out_of_window: zero`). Under `readout_anchor: gene-tss`, a gene whose TSS no window predicts has all its pairs written false with score 0. The reproduction tables in `scores/avsec2021/` and `scores/avsec2026/`, and some in `scores/preprint/reproductions/`, do not have this column |
| `score` | the enhancer–gene score under the config's protocol |
| `score__<kernel>-<normalise>[-ms<0/1>][-r<order>]` | with `--free-grid`: the same maps reduced with another pooling kernel (`g<W>t<t>`, a Gaussian as wide as the flat window `s<W>`, truncated at t sigma) and normalisation. With `--free-mean-subtract`, `-ms0`/`-ms1` is the `mean_subtract` value; on multi-replicate runs `-rbefore`/`-rafter` is the `replicate_abs_order` |
| `score__signed-backbone` | with `--free-grid`: the signed score (`abs_map: false`) of the first grid cell, `g500t1` (`s3000` for a flat-window config), not of the config's own kernel |
| `nu_<statistic>[-ms<0/1>]` | with `--free-grid`: each gene's map divisor under every `normalise` value (`nu_global` is the one `normalise: global` divides by); where a pair has one map, `score__<kernel>-none` divided by it is that normalisation's score. A few older tables lack them; a re-run writes them |
| `score__rep<k>` | in some shipped Flashzoi and Cerberus tables only: replicate k's own `score`, which the released code does not write |

The shipped tables with `-ms0`/`-ms1` columns were run with `--free-mean-subtract`, which their `reproducing.tsv`
notes name. On multi-replicate runs with `replicate_abs_order: after` the flag also moves `score` in its last bits, so
an exact rebuild of such a table needs it. Tables that are not E2GScore runs have their own columns: the expert
models' `gene`, `enhancer`, `score` and `in_window` (true where the model scores the pair), and AlphaGenome 2's one
column per readout.

## In-silico mutagenesis runs

An ISM run reduces its perturbation draws to one statistic. `--ism-draws run.npz` keeps the draws, and
`scripts/ism_statistic_tables.py` then writes one score table per statistic from them, with no further model call:

```bash
python3 score_eg.py --config configs/unified-t1-backbone-enformer-pertrack-ism.yaml \
    --set anchor=single-tss --set ism_mode=eulerian-dinuc-shuffle --set ism_shuffles=5 \
    --fasta /path/to/hg38.fa --out run.scores.tsv --ism-draws run.ism_draws.npz
python3 scripts/ism_statistic_tables.py --config configs/unified-t1-backbone-enformer-pertrack-ism.yaml \
    --set anchor=single-tss --set ism_mode=eulerian-dinuc-shuffle --set ism_shuffles=5 \
    --scores run.scores.tsv --draws run.ism_draws.npz --strand-mask auto --prefix out/run
```

The workshop paper's matched ISM protocol reads `log_abs_diff` over ten draws: five at `seed=0` and five at
`seed=1`, passed as two `--draws` arguments.

## Speed

`score_eg.py` caches everything the pair reduction derives from a map but not from the enhancer and memoises the
Gaussian weights (both bit-identical to the uncached computation; the self-test compares them), and encodes one-hot
input from a byte table. AlphaGenome's 1 bp decoder runs only over the readout span plus a 2,048 bp halo (its
receptive field is 762 bp per side). A run holds one gene's maps at a time.

## Determinism

Re-scoring is not bit-exact. On the CPU, two forward passes of the same input can differ slightly (Enformer: up to
about 7e-6 of the readout in the runs measured); cuDNN's backward pass is not deterministic, so a GPU reproduces itself
only to about 1e-4 relative; and the CPU differs from the GPUs the tables were computed on by about 1e-3 relative (from
4e-4 to 1.7e-3 in four Enformer re-runs of one or two genes on a CPU; more where a major-TSS anchor is re-picked
between near-tied candidates), so a CPU re-run may need `scripts/compare_scores.py --rtol 2e-3`.
These differences are far below the bootstrap intervals the papers report.

## Correctness guards

**The reverse-complement frame.** A reverse-complement augmentation feeds the model the reverse-complemented input, so
on that pass output bin `b` is genomic bin `n_bins - 1 - b` and the `+` tracks carry the `-` strand; the gene's readout
must be read in that frame. Four layers make any other reading impossible for the engine's three methods, on every
model (a method added by an add-on extends layer 3: [extending.md](extending.md#add-a-method)):

1. **One mapping.** `frame_for` is the only place an augmentation becomes a readout frame; the gene scalar and the
   attention query both take their bins from it.
2. **No silent default.** Every model pass runs inside `augmented_frame`, and a readout built there for any other
   augmentation, a forgotten `aug=` included, raises `FrameError`.
3. **An exact probe on the real geometry.** Before the first model call of every run, `frame_selftest` drives the
   production readout, the gradient map, the attention query (on Enformer's token grid; larger grids are skipped) and
   the augmentation mapping of a lesion interval through a stand-in that is exactly reverse-complement and
   whole-bin-shift equivariant on the model's own geometry, and requires every augmented pass to reproduce the forward
   pass. It must also be able to fail: reading the forward frame on the rc pass has to change the readout, or the
   probe reports itself blind. It needs no weights: `score_eg.frame_selftest(score_eg.MODEL_META[model], theta)`
   certifies a config on a model's geometry.
4. **The real model agrees with itself.** `FrameAgreementGate` compares each gene's reverse-complement readout with its
   forward readout from the passes the run makes anyway, and stops the run if the median |log ratio| over 16 genes
   exceeds 0.5. `SCORE_EG_FRAME_GATE_MAX` changes the threshold and `SCORE_EG_FRAME_GATE=off` disables it.

Shifts are either under half an output bin, where the readout stays put, or a whole number of bins, where it follows;
anything in between is refused. The ISM lesion is placed in each pass's own frame, centred on the enhancer midpoint,
so with an even `ism_window` the reverse-complement pass lesions the forward window moved by one base. The manifest
records the probe's certificate and the gate's verdict under `runtime.frame_guard`.

**Checked readout derivatives.** Every backend differentiates a mirror of the gene scalar and checks it against the
scalar itself on every call. Enformer forms dU/dy in closed form in float64 where the scalar is linear-then-log (every
shipped config; `runtime.dudy`; `SCORE_EG_ENF_DUDY=numeric` forces float64 central differences) and audits it by
central differences. Borzoi, Flashzoi and Cerberus use a float64 torch mirror, gated in value (1e-9) and, by central
differences, in derivative. AlphaGenome (a torch mirror) and NTv3 (a closed form) work in float32 and gate the value
at 1e-5 relative to the scalar.

**TF32 off.** On Ampere and newer GPUs torch would otherwise run convolutions with a 10-bit mantissa. Every backend
pins TF32 off at construction (Cerberus also requires `TRITON_F32_DEFAULT=ieee` for its Triton kernels).

`python3 score.py --self-test` checks the engine and its three built-in models (Enformer, Borzoi, AlphaGenome); it
does not exercise the add-on models, screens or methods. Each add-on model has its own `tests/test_<model>_backend.py`.

## Adding a model

A model is an adapter, `backend_<model>.py`, and a registration in `addons/`; `score_eg.py` does not change. The
contract, the registration calls and the checks are in [extending.md](extending.md#add-a-model).
