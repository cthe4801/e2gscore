# Extending E2GScore

New CRISPRi screens, cell types, models, implementations of a model and attribution methods are add-ons: Python
modules in `addons/` that register with the engine through [`addons/registry.py`](../addons/registry.py) when they are
imported. `score_eg.py` and the shipped backends do not change, and a registration only adds: it never changes a
value that exists, so every shipped config resolves as before. The shipped add-ons are the worked examples:
[`tss_rules.py`](../addons/tss_rules.py) (screens), [`astrocytes.py`](../addons/astrocytes.py) (a screen in a new
cell type, with its track sets), [`ntv3_register.py`](../addons/ntv3_register.py) (a model) and
[`backend_alphagenome_lean.py`](../addons/backend_alphagenome_lean.py) (a second implementation of a model).

Load an add-on with `--addon <module>` (repeatable), which `score.py`, `scripts/check_screen.py`,
`scripts/evaluate.py`, `scripts/check_backend.py`, `scripts/build_screen_tss_sets.py` and the steps that derive a
table from a run (`scripts/ism_statistic_tables.py`, `ism_strand_auto.py`, `promoters_only.py`) take: the module is
found on the Python path (the repository root, `addons/` or `PYTHONPATH`), and a run's manifest lists it under
`runtime.addons`. An import line in `score.py`, beside the shipped add-ons, makes it permanent and known to every
script that imports `score`. Keep on `--addon` an add-on that adds a setting (a method's), so that the shipped schema
([parameters](parameters.md)) stays the default, and a model that no `reproducing.tsv` row runs:
`tests/test_release_consistency.py` refuses a registered model without a row.

| call (`import registry as R`) | registers |
|---|---|
| `R.register_screen(name, table, key="gene_id")` | a screen: its pair table and the column its genes are keyed on |
| `R.register_track_set(meta, (assay, cell_type), tracks, strands, transform=None, positional=False)` | the tracks one readout reads on one model |
| `R.register_model(meta, requirements, build, replicates=())` | a model: its `ModelMeta`, what a real run needs (quoted when its packages are missing and the repository has no `requirements-<model>.txt` for it), the builder of its backend |
| `R.register_backend(model, build)` | the backend real runs of an engine-built model get |
| `R.extend_choices(name, *values)` | new values of a setting |
| `R.add_param(name, score_eg.Param(...))` | a new setting |
| `R.put(table, key, value, where)` | one entry of another engine table (a gene alias, a list of head indices) |
| `R.wrap(name, fn)` | `score_eg.<name> = fn`; returns the function it replaces, which `fn` calls for what it leaves alone |
| `R.on_backend(hook)` | `hook(backend)` on every backend built from then on, the synthetic stand-in included |

`build(theta, device, fasta)` returns the backend of a real run; synthetic runs keep the engine's stand-in. Each
add-on runs once per process: reloading one is not supported.

## Add a screen

**The table.** `inputs/<screen>.hg38.tsv.gz`: tab-separated, one row per tested enhancer–gene pair, hg38.

| column | read by | content |
|---|---|---|
| `gene_id` or `gene_symbol` | engine | the gene key: the column the registration names (`gene_id` is an Ensembl id; the lookup ignores a version suffix) |
| `chrom` | engine | the FASTA's sequence name: `chr1` ... `chrX` |
| `enhancer_start`, `enhancer_end` | engine | the element, integer coordinates |
| `enhancer_id` | engine | the element's name; one row per (gene, element) |
| `tss` | engine | the gene's TSS: the reference of `distance_to_tss`, and the window centre under `anchor: single-tss` without `tss_major` |
| `significant` | evaluation | `1` if the screen found that silencing the element decreased the gene's expression, else `0` (integers) |
| `distance` | evaluation | in bp, from the element midpoint `(enhancer_start + enhancer_end) // 2` to `tss` (its sign is ignored); the distance bins and the `rf-<model>` supports (the pairs within Enformer's, Borzoi's and AlphaGenome's reach; another model's reach comes from its tables' `in_window`, in the `common-reachable` support) |
| `enhancer_mid` | TSS-rule builders | `(enhancer_start + enhancer_end) // 2` |
| `screen` | evaluation | optional in a screen's own table; a table at another TSS rule, built from this one, names this screen here and is evaluated on this screen's labels and distances |

Other columns (`effect_size`, `adjusted_p`, ...) are kept as documentation; nothing requires them.

- **One TSS per gene.** A gene's TSS is the `tss` of its first row, used for every pair of the gene: give each gene
  one `tss`.
- **Genes resolve in GENCODE.** Strand, transcript starts and exons come from the run's `gencode` release, not from
  the table. A key the release lacks stops the load: map a reissued gene id to its successor at the same locus with
  `R.put(S.GENE_ID_ALIASES, old, new, "GENE_ID_ALIASES")`, drop a gene with no successor with
  `R.put(S.GENE_ID_RETIRED, gene_id, reason, "GENE_ID_RETIRED")` (each load prints both), and a renamed symbol
  with `R.put(S.SYMBOL_ALIASES, old, new, "SYMBOL_ALIASES")`. A symbol key reads only the records on the row's
  chromosome (a record elsewhere is another locus, so the gene is then missing), preferring a protein-coding one,
  then the one with most TSSs.
- **Row order.** The table's order sets its score tables' order: [output](scoring.md#output).

Build the table with a script that reads the published release and refuses counts it does not expect, so that the
file can be rebuilt and checked: `scripts/build_green_table.py` is the model.

**Register it.** `addons/myscreen.py`:

```python
import registry as R

R.register_screen("myscreen", "inputs/myscreen.hg38.tsv")      # key="gene_symbol" for a symbol-keyed table
```

The path is relative to the repository, or absolute; the engine reads the `.gz` when the plain file is absent.

**Check it without a model.**

```bash
python3 scripts/check_screen.py --table inputs/myscreen.hg38.tsv.gz --key gene_id
python3 score.py --addon myscreen --config <config> --set screen=myscreen --print-config
```

`scripts/check_screen.py` holds the table to the contract above. `--print-config` resolves the name without opening
the table, `--backend synthetic` scores a built-in toy cohort whatever the screen, and a real run loads the model
before the table, so check the table first.

**Choose the protocol.** `cell_type` does not follow `screen`: start from a config of the screen's cell type, or set
`cell_type` ([add a cell type](#add-a-cell-type) if no model reads it yet). Some protocols need more per-screen data:

- The preprint's main protocol reads the MANE Select TSS: build `inputs/<screen>.maneTSS.hg38.tsv.gz` with
  `scripts/build_screen_mane_table.py`, from a table keyed on unversioned Ensembl `gene_id` with an `enhancer_mid`
  column, and register it as `<screen>-mane`, as `addons/tss_rules.py` does.
- CAGE at every TSS with `readout_tss_set: protein-coding` reads `data/gencode_v50_<screen>_tss_sets.json`, which
  `scripts/build_screen_tss_sets.py` builds, given `--addon myscreen`, for a screen keyed on `gene_id`.
- Configs run with `--anchors` read major-TSS tables per screen in `data/anchors/`, which `scripts/tss_piece_*.py`
  build for the two benchmark screens; another screen or cell type first extends their tables (`POOL`, `GROUPS` and
  `TAGS`: the SCOPE paragraph of `scripts/tss_piece_lib.py`).

**Score.** A few genes on the CPU first, then the whole screen in two shards, one per GPU:

```bash
python3 score.py --addon myscreen --config <config> --set screen=myscreen --only-genes <gene>,<gene> \
    --device cpu --fasta hg38.fa --out few.tsv
python3 score.py --addon myscreen --config <config> --set screen=myscreen --shard 0/2 --device cuda:0 \
    --fasta hg38.fa --out part0.tsv --manifest part0.manifest.json
python3 score.py --addon myscreen --config <config> --set screen=myscreen --shard 1/2 --device cuda:1 \
    --fasta hg38.fa --out part1.tsv --manifest part1.manifest.json
python3 scripts/merge_shards.py part0.tsv part1.tsv --out scores.tsv
```

**Evaluate.**

```bash
python3 scripts/evaluate.py --addon myscreen scores.tsv other.scores.tsv
```

Labels and distances come from the pair table of the screen the score tables name in their `screen` column; tables
of a TSS rule (`myscreen-mane`) are evaluated on their screen's own labels and distances. It prints auPRC with 95%
intervals and the paired differences between tables, on all pairs and on the pairs within reach of every model
compared, overall and by distance. The bootstrap resamples connected components of the gene–element graph: a small
screen has few, and intervals from few are unreliable. How these quick statistics differ from the preprint's is in
the docstring of `scripts/evaluate.py`.

## Add a cell type

A cell type is a value of `cell_type` and, on each model that should read it, the tracks of that cell type for each
assay. `addons/astrocytes.py` registers one on Enformer, Borzoi and AlphaGenome:

```python
import registry as R
import score_eg as S
import backend_alphagenome as BA

# ENFORMER_TRACKS, BORZOI_TRACKS with BORZOI_STRANDS, AG_HEADS: the cell type's tracks in the track tables below
R.extend_choices("cell_type", "mycells")
R.register_track_set(S.ENFORMER_META, ("cage", "mycells"), ENFORMER_TRACKS, strands={})
R.register_track_set(S.BORZOI_META, ("rnaseq", "mycells"), BORZOI_TRACKS, strands=BORZOI_STRANDS,
                     transform=(0.3, 0.75, 384.0))           # Borzoi's RNA-seq constants
R.put(BA.ABSOLUTE_TRACKS, ("rnaseq", "mycells"), AG_HEADS, "ABSOLUTE_TRACKS")
R.register_track_set(S.ALPHAGENOME_META, ("rnaseq", "mycells"), (0, 1), strands={0: "+", 1: "-"}, positional=True)
```

| model | track table | `tracks` | `strands` | also |
|---|---|---|---|---|
| Enformer | Basenji2's `manuscripts/cross2020/targets_human.txt` in [calico/basenji](https://github.com/calico/basenji): the row index is the head index | head indices | `{}` (unstranded) | |
| Borzoi, Flashzoi | `precomputed/targets.txt` of the `borzoi-pytorch` package: `index`; a stranded track's identifier ends in its strand, and the two tracks of a pair name each other in `strand_pair` | head indices | `+` or `-` per stranded track (the CAGE tracks already have theirs) | `transform`: the set's (scale, exponent, clip_soft) from the table's `scale`, `sum_stat` (`sum`: 1.0, `sum_sqrt`: 0.75) and `clip_soft`. Flashzoi shares Borzoi's tables: one registration serves both |
| Cerberus | `data/cerberus_targets_human.txt` | head indices | `+` or `-` per track (the last character of its identifier there) | `transform`: (scale, 0.5, None) |
| AlphaGenome | `data/track_metadata_human.parquet` of the `alphagenome_pytorch` package: `track_index` within each `output_type`, and each track's `strand` | positions `0..n-1` into the set's head indices | per position, `positional=True` | the head indices, in `backend_alphagenome.ABSOLUTE_TRACKS` (above) |
| NTv3 | `track_metadata.json` in the weights folder: the sample names | positions `0..2n-1`: each sample's `+` track, then each `-` track | per position, `positional=True` | the sample names: `R.put(backend_ntv3.TRACK_SAMPLES, key, samples, "TRACK_SAMPLES")`; the backend finds their tracks and strands in that file at load |

Take every index and strand from these tables: the registry, `--print-config` and the frame probe accept any index of
the right kind, so a track of another cell type or strand passes them.

The registry refuses a track without a strand on a stranded model and a set without transform constants on a model
that un-squashes per set. A `tss_major` run picks the major TSS from the `tss_major_assay` set of `cell_type`, or of
`tss_major_cell_type`, whose choices `R.extend_choices` extends the same way.

**Check it.** `--print-config` shows the tracks the readout reads (`resolved.tracks`). The frame probe certifies the
engine's reading of the model's real geometry, without weights:

```bash
python3 -c 'import score, mycells, score_eg as S
t = S.fill_defaults(S.apply_overrides(S.load_config("<config>"), ["cell_type=mycells", "tta=rc"]))
S.validate(t); print(S.frame_selftest(S.MODEL_META[t["model"]], t)["status"])'
```

`--backend synthetic` is no check of a track set ([why](scoring.md#try-one-gene-first)). With the model's weights,
`scripts/check_backend.py --addon mycells --config <config> --set cell_type=mycells --gene <gene> --fasta hg38.fa`
checks that the set's tracks come back filled and finite (its `forward:` lines) and that the gradient of its readout
agrees with central differences (its `gradient:` lines).

## Add a model

A model is an adapter, `backend_<model>.py`, and a registration, `addons/<model>_register.py`.
`tests/test_example_backend.py` is a complete worked example (a small torch model, scored on the CPU in seconds);
`addons/ntv3_register.py` and `backend_ntv3.py` are a real one.

**What to write.** Only `forward` is required. Everything else is optional, and you can add it later:

| methods in the adapter | what works |
|---|---|
| `forward` | in-silico mutagenesis (ISM) |
| `forward` and `scalar_gradient` | ISM and input gradients |
| `encode`, `decode` and a one-line `forward` | faster ISM |
| `encode`, `decode`, a one-line `forward` and `scalar_gradient` | faster ISM and input gradients |

`attention` adds attention scores, for a model that has attention. You never write a backward pass: PyTorch or JAX
works it out, and `scalar_gradient` is about eight lines. Each method's rules are in the table below.

**Register it.**

```python
import registry as R
import score_eg as S

META = S.ModelMeta(
    name="mymodel", seq_len=16_384, bin_size=128, n_bins=128,
    has_attention=False, scalar_is_squashed=False, transform_generation="none", log_base="e",
    has_strand_column=False, tracks={("cage", "k562"): (0,), ("dnase", "k562"): (1,)})


def build(theta, device="cuda", fasta=None):
    from backend_mymodel import MyModelBackend           # the model's packages load here, not at registration
    return MyModelBackend(S.MODEL_META["mymodel"], device=device)


R.register_model(META, "torch, and the weights at <where>", build)
R.extend_choices("assay", "dnase")                        # an assay no other model reads
```

| `ModelMeta` field | meaning |
|---|---|
| `seq_len`, `bin_size`, `n_bins` | input length, output bin size (bp) and the bins `forward` returns at inference. The model predicts the centre of its input: `crop_bins = (seq_len // bin_size - n_bins) // 2` bins are cropped from each side |
| `tracks` | `(assay, cell_type)` → the columns of `forward`'s output that readout reads: head indices when `forward` returns every track (Enformer, Borzoi), positions `0..n-1` when it returns only the set's tracks (AlphaGenome, NTv3) |
| `has_strand_column`, `track_strand`, `track_strand_by_set` | whether tracks are stranded, and each track's `+`, `-` or `.` (`track_strand_by_set` where each set is numbered from 0). A track with no strand is read for genes on both strands |
| `scalar_is_squashed`, `transform_generation`, `transform_constants` | whether outputs are on a squashed scale the engine inverts per set: only Borzoi's (`old`) and Cerberus's (`new`) transforms. Return signal units instead: `False`, `"none"` |
| `log_base` | `"e"` or `"2"`, the logarithm of `log_scalar` |
| `has_attention` | whether the model has attention to read (`attention()` is whether the adapter reads it) |
| `attention_bp` | bp per attention token, where a token is not one output bin (`None`: it is). The engine reads a token as an output bin, so it refuses `method: attention` on any other grid |

The registration is all `score.py` needs: with `--addon mymodel_register`, `--print-config` and `--backend synthetic`
run with `--set model=mymodel` and no config of the model's own. A new assay pairs with any `region` unless
`R.put(S.READOUT_SCHEMES, "dnase", "tss", "READOUT_SCHEMES")` restricts it under `_protocol: unified-t1`.

**The adapter** subclasses `score_eg.Backend` (the engine finds what an adapter implements by comparing its methods
with `Backend`'s; set `IMPLEMENTS` if a method is overridden only to raise) and sets `self.meta`.

| method | serves | contract |
|---|---|---|
| `forward(x, replicate)` | `ism`, `tss_major` | `x`: float64 one-hot, shape (seq_len, 4), columns A C G T, an all-zero row for N, already augmented (shifted, reverse-complemented) and, for ISM, perturbed by the engine: never augment again. `replicate`: 1 to `replicates`, passed by keyword by the major-TSS search; refuse a value the model lacks (the metadata has no fold count, so the engine cannot). Return (n_bins, n_tracks): row `b` is input bases `(crop_bins + b) * bin_size` to `(crop_bins + b + 1) * bin_size`; the columns of the run's readout and major-TSS sets are filled (others may be NaN). Assert the shape: the engine indexes rows by bin without checking. The array may be a buffer the backend reuses on its next call (Borzoi's): a caller copies it to keep it |
| `scalar_gradient(x, replicate, scalar_fn)` | `gradient` | the gradient of `scalar_fn(forward(x))` with respect to `x`, shape (seq_len, 4), raw (the engine reads the reference base). `scalar_fn` is numpy and reads only `scalar_fn.bins` × `scalar_fn.tracks` of `y`: form dU/dy there in float64, then one vector–Jacobian product. Set `self._last_u = scalar_fn(y)` and `self._last_T = scalar_fn.linear(y)` on every call: the frame agreement gate reads `_last_T` and checks nothing without it |
| `attention(x, replicate, how)` | `attention` | square attention over the input in steps of `bin_size` (Enformer's tokens): the engine reads row `b + crop_bins` for output bin `b` |
| `encode(x, replicate)` and `decode(z, replicate)` | `ism`, faster | optional: `forward` in two halves (below) |
| `provenance()` | manifest | optional: a dict recorded under `runtime` |

In torch (`backend_mymodel.py` imports `torch` and `score_eg as S`; the registration imports it only in `build`):

```python
def scalar_gradient(self, x, replicate, scalar_fn):
    t = torch.as_tensor(x, dtype=torch.float32, device=self.device).requires_grad_(True)
    y = self.net(t)                                                   # (n_bins, n_tracks)
    y64 = y.detach().double().cpu().numpy()
    self._last_u, self._last_T = scalar_fn(y64), scalar_fn.linear(y64)
    dudy = S.SyntheticBackend._dscalar_dy(y64, scalar_fn)             # float64 central differences, readout entries
    g, = torch.autograd.grad(y, t, grad_outputs=torch.as_tensor(dudy, dtype=y.dtype, device=y.device))
    return g.cpu().numpy()
```

Central differences cost two readout evaluations per entry read; for exon readouts use a closed form
(`backend_enformer.py`) or a torch mirror of the readout checked against `scalar_fn` on every call
(`AlphaGenomeBackend.scalar_gradient` in `backend_alphagenome.py`). Construct the model in `eval()` mode, with
parameters that need no gradient, and turn TF32 off before the first kernel, as `pin_fp32` in
`backends_shared.py` does (JAX: `jax_default_matmul_precision="highest"`; TensorFlow:
`tf.config.experimental.enable_tensor_float_32_execution(False)`). A model that reads more than the one-hot sequence
learns which window `x` is by wrapping `one_hot` in its registration (`addons/ntv3_register.py`), and then refuses
inputs that are not that window (`backend_ntv3.py`): such a model serves no method that differentiates at other
inputs.

**Make ISM faster.** Write `forward` as two methods, and E2GScore does the caching:

```python
def encode(self, x, replicate):             # the part that only reads nearby DNA: convolutions and pooling
    with torch.no_grad():
        return self.net.encoder(self.tensor(x))

def decode(self, z, replicate):             # everything after it: transformer, output head
    with torch.no_grad():
        return self.net.rest(z).cpu().numpy()

def forward(self, x, replicate):
    return self.decode(self.encode(x, replicate), replicate)
```

ISM then runs `encode` once per gene window, and for each shuffle again only on the stretch that changed, plus a
margin. `decode` runs in full every time. `encode` must also take a shorter stretch than the whole window (a multiple
of 2,048 bp where `seq_len` allows). It returns one array, or a list, tuple or dict of arrays (PyTorch, JAX or NumPy),
with the positions on the last axis. A U-Net also returns its skip connections.

E2GScore checks the split as it runs: `encode` must give the same values for a stretch wherever it lies, and `decode`
must give `forward`'s prediction. If either fails, that model's ISM runs a whole forward pass for every shuffle, as it
would without `encode`, and says why (the manifest records it as `runtime.ism_fast.full_loop_because`).
`scripts/check_backend.py` tests the split before you score anything; `tests/test_ism_fast_split.py` has examples that
hold and examples that do not.

**Environment.** Name the packages in `requirements-<model>.txt` (the engine's install hint names that file) and
install them in an environment of their own. The engine checks `--device` with torch where torch is installed, so a
JAX or TensorFlow adapter, which picks its own accelerator, runs with `--device cpu` where that torch has no GPU.

**Check it.**

- `python3 scripts/check_backend.py --addon mymodel_register --config <config> --set model=mymodel --gene <gene>
  --fasta hg38.fa`: the geometry, the rows `forward` returns, the frames, the gradient against central differences of
  the readout, and `_last_u` and `_last_T`. Each central difference starts at the step `--eps` and is refined while
  it disagrees with the gradient and round-off allows, so a ReLU or max-pool kink inside a step does not fail a right
  gradient.
- Score a few genes whose pairs the model's window reaches, with `--set tta=rc --manifest run.json`:
  `runtime.frame_guard.agreement.status` must be `passed`. `no-readout` means the adapter left `_last_T` unset;
  `no-pairs`, that no gene was scored with a reverse-complement pass.
- Give the model its own `tests/test_<model>_backend.py`, as Flashzoi, Cerberus and NTv3 have: neither
  [the self-test](scoring.md#correctness-guards) nor the frame probe that opens every run checks that the declared
  geometry describes the model.

In-silico mutagenesis runs a model without `encode` and `decode` (or a session of its own, `SESSIONS` in
`addons/ism_fast.py`) through the full loop, and the manifest counts it under `runtime.ism_fast.stats.fallback`.
The `data/anchors/` tables were computed per model: a new model's anchored configs need anchors of its own. Outputs under a model's licence terms get a
`NOTICE-<model>.md`, as AlphaGenome and NTv3 have. E2GMap runs AlphaGenome only (see
[the map](../e2gmap/README.md#change-the-map)).

## Second implementation

Another implementation of a model this repository supports (another framework, a faster port, the same weights and
heads) keeps the model's name and replaces its backend, as `addons/backend_alphagenome_lean.py` does:

```python
import registry as R
import score_eg as S


def build(theta, device="cuda", fasta=None):
    from backend_my_enformer import MyEnformerBackend
    return MyEnformerBackend(S.MODEL_META["enformer"], device=device)


R.register_backend("enformer", build)
```

The configs, the anchor tables in `data/anchors/` and the shipped score tables then apply unchanged, and the
backend's `provenance()` names the implementation in the manifest. A new `model` name would be a new model: the
engine refuses another model's anchors. `register_backend` serves the models the engine builds (Enformer, Borzoi,
AlphaGenome) once: `--lean-alphagenome` is AlphaGenome's, so it does not combine with another. An add-on model
already has a builder, which `R.BUILDERS[model] = build` replaces.

**Prove the match** on a gene of each strand, against the shipped table of the same config:

```bash
python3 score.py --addon my_enformer --config configs/preprint/green-t1-enf-cage.yaml \
    --only-genes ENSG00000122861,ENSG00000148677 --device cpu --fasta hg38.fa --out two_genes.tsv
python3 scripts/compare_scores.py two_genes.tsv scores/preprint/astrocytes/green-t1-enf-cage.scores.tsv.gz
```

Expect [the devices' differences](scoring.md#determinism), not bit-for-bit agreement. The shipped table's other
columns need the flags of its `reproducing.tsv` note ([output](scoring.md#output)).

## Add a method

An attribution method is an add-on too, loaded with `--addon`. Two facts first: `method: gradient` reads the input
gradient at each position's reference base, which for a one-hot input is gradient × input, and occlusion (an
all-zero block of `ism_window` bp centred on the element) is `method: ism` with `ism_mode: zero-replace`.

**A gradient method is a setting of `method: gradient`.** One that averages input gradients over inputs, such as
integrated gradients, wraps `gradient_map` with a stand-in for the backend whose `scalar_gradient` returns the
average. The engine then applies everything it applies to gradients: the frame probe, `bin_abs_order`,
`--free-grid` and its checks. Integrated gradients from the all-zero input, read at the reference base (with
`mean_subtract: false`):

```python
import registry as R
import score_eg as S


class PathMean:
    """The backend, with scalar_gradient averaged over x * s / m, s = 1..m: the path from the all-zero input."""

    def __init__(self, backend, m):
        self.backend, self.m = backend, m

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def scalar_gradient(self, x, replicate, scalar_fn):
        # the last step is x itself, so the backend's _last_T is the readout of x, as the agreement gate needs
        return sum(self.backend.scalar_gradient(x * (s / self.m), replicate, scalar_fn)
                   for s in range(1, self.m + 1)) / self.m


def gradient_map(x, gene, w, r, theta, rho, backend, a=None):
    m = theta["ig_steps"]
    return _gradient_map(x, gene, w, r, theta, rho, PathMean(backend, m) if m else backend, a)


def validate(theta):
    S.refuse(theta["ig_steps"] is not None and theta["method"] != "gradient",
             "ig_steps is a setting of method: gradient")
    return _validate(theta)


R.add_param("ig_steps", S.Param((2, 4, 8, 16, 32), None, kind="int",
                                note="method: gradient: average the gradient over this many steps from zero"))
_gradient_map = R.wrap("gradient_map", gradient_map)
_validate = R.wrap("validate", validate)
```

A method that perturbs the input at random, such as SmoothGrad, draws its noise in the window's frame and augments it
as `x` is, with `S.augment(noise, a or S.Aug())`, before adding it to `x` (`gradient_map` receives the pass's
augmentation as `a`): noise drawn in `x`'s own frame differs between the passes, and the frame probe refuses it.

**Any other map is a new `method` value.** Add the value and the backend method it needs, compute the map in the
augmented frame and map it back with `unaugment`, and extend the frame probe, whose map check knows only `gradient`
and `attention`: without the extension the manifest records the probe as passed and nothing has checked the map.
Integrated gradients from the uniform baseline (0.25 per base) is not a gradient read at the reference base:

```python
import numpy as np

import registry as R
import score_eg as S

NAME, STEPS = "ig-uniform", 16


def ig_map(x, gene, w, r, theta, rho, backend, a):
    """(L,) map in x's frame: (x - x0) . the gradient averaged along the path from x0 to x."""
    x0 = np.full_like(x, 0.25)
    u = S.gene_scalar_fn(gene, w, theta, rho, aug=a)
    G = sum(backend.scalar_gradient(x0 + (s / STEPS) * (x - x0), r, u) for s in range(1, STEPS + 1)) / STEPS
    return ((x - x0) * G).sum(axis=1)


def attribution_map(w, gene, r, a, theta, rho, backend):
    if theta["method"] != NAME:
        return _attribution_map(w, gene, r, a, theta, rho, backend)
    x = S.augment(S.one_hot(w, gene, backend), a)
    with S.augmented_frame(a):
        m = ig_map(x, gene, w, r, theta, rho, backend, a)
    return S.unaugment(m, a)


def validate(theta):
    S.refuse(theta["method"] == NAME and theta["bin_abs_order"] == "before",
             f"bin_abs_order=before is a setting of method: gradient, not of {NAME}")
    return _validate(theta)


def frame_selftest(meta, theta):
    """The engine's probe checks the gradient and attention maps only; probe this method's map the same way."""
    rep = _frame_selftest(meta, theta)
    if theta["method"] != NAME or "map_checks" in rep:
        return rep
    th = dict(theta, replicates=1, tss_major=False)
    rho = S.resolve(th, meta)
    probe, bs = S.FrameProbeBackend(meta, rho), meta.bin_size
    w, genes = S._probe_genes(meta, bs, rep.get("probe_window", 0))
    n = 0
    for g in genes:
        m0 = S.attribution_map(w, g, 1, S.Aug(0, False), th, rho, probe)
        scale = float(np.max(np.abs(m0)))
        for a in (S.Aug(0, True), S.Aug(bs, False), S.Aug(-2 * bs, False), S.Aug(bs, True)):
            err = float(np.max(np.abs(S.attribution_map(w, g, 1, a, th, rho, probe) - m0)))
            if not (scale > 0 and err <= 1e-9 * scale):
                raise S.FrameError(f"frame probe ({meta.name}, {g.strand}, {a}): the {NAME} map is not in the "
                                   "forward frame")
            n += 1
    rep["map_checks"] = n
    return rep


R.extend_choices("method", NAME)
R.put(S.METHOD_REQUIRES, NAME, "scalar_gradient", "METHOD_REQUIRES")
_attribution_map = R.wrap("attribution_map", attribution_map)
_validate = R.wrap("validate", validate)
_frame_selftest = R.wrap("frame_selftest", frame_selftest)
```

A new method's map is read on a 1 bp grid (only `attention` maps are coarser), and `--free-grid` accepts gradient
and attention maps only. The NTv3 adapter differentiates only at the reference sequence, so it serves neither
example. Neither example changes a shipped table: unset, `ig_steps` leaves `method: gradient` as it was.

**Test and compare.** `--backend synthetic` runs a method on the stand-in model without weights; with
`--set tta=rc --manifest run.json`, `runtime.frame_guard` must report `passed` (and `map_checks` for a new method).
Then score a few K562 genes with a shipped config and compare with the model's shipped gradient and ISM tables;
`scripts/evaluate.py` scores the pairs every table holds:

```bash
python3 score.py --addon ig_uniform --config configs/preprint/gschwind-t1-enf-cage-mane.yaml \
    --set method=ig-uniform --only-genes <gene>,<gene> --device cpu --fasta hg38.fa --out few.tsv
python3 scripts/evaluate.py few.tsv scores/preprint/k562/gschwind-t1-enf-cage-mane.scores.tsv.gz \
    scores/preprint/k562/gschwind-ism-enf-st-cage-maneSTAT10A-log_abs_diff.scores.tsv.gz
```

## Change the map

E2GMap's genes, elements, readouts and cutoffs, and what is fixed (the model, the window, the attribution):
[e2gmap/README.md](../e2gmap/README.md#change-the-map).
