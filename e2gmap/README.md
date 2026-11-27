# E2GMap: the genome-wide enhancer–gene map

The published map is browsable at [e2gscore.com](https://e2gscore.com).

E2GMap scores every protein-coding gene against every candidate regulatory element its model can reach: the 20,094
genes of `inputs/map_genes_c1.txt` against the ENCODE SCREEN v4 registry (`inputs/screen_ccres_v4.GRCh38.bed.gz`),
with AlphaGenome 1 input gradients under the E2GScore protocol of `e2gmap/configs/map-ag-registry.yaml` (window centred
on the gene, CAGE summed over every transcript start, RNA-seq over the exons, Gaussian pooling over each element).
Each gene costs one forward pass and one backward pass per readout: 669 readouts (396 RNA-seq and 273 CAGE tracks
across biosamples). The per-gene computation is the engine's (`score_eg.py`, unchanged); this folder adds the map's
driver around it and the pieces the map needs, attached at import (`engine_seams.py`).

## Run it

Environment: `pip install -r e2gmap/requirements.txt` (Python 3.12: the AlphaGenome environment plus pandas, h5py,
zarr and pyarrow), `ALPHAGENOME_PT_WEIGHTS` (see `requirements-alphagenome.txt`) and an indexed hg38 FASTA. From the
repository root:

```bash
# the genes of the published map, every readout, on every visible GPU (plan first: GPU-hours, disk, cutoffs)
python3 e2gmap/run_map.py --genes inputs/map_genes_c1.txt --fasta hg38.fa --out map_c1 --plan-only
python3 e2gmap/run_map.py --genes inputs/map_genes_c1.txt --fasta hg38.fa --out map_c1 --comparators DIR

# a test on a CPU: two genes, two readouts per assay (15 to 40 minutes a gene on 8 cores, about 55 GB of memory)
printf "ENSG00000184897\nENSG00000171223\n" > two_genes.txt
python3 e2gmap/run_map.py --genes two_genes.txt --fasta hg38.fa --out map_test --devices cpu --threads 8 \
    --readouts 2 --comparators none --campaign C0-test
```

`run_map.py` runs the four steps below and resumes where it stopped when run again with the same `--out`. The plan
prints the GPU-hours (the published map: 4,649), the disk before compression (the published map: about 1 TB of gene
files, as much again in the release, and 118 GB of scratch for derive; its gene files hold about 820 GB compressed)
and whether derive can set the link cutoffs from these genes. The configuration's memory plan assumes a GPU with about
140 GiB; on a smaller GPU add `--checkpoints` (the same computation, slower). `--comparators none` writes "no call" in
the ENCODE-rE2G and ABC columns (a test, not a release).

| step | code | what it writes in `--out` |
|---|---|---|
| plan | `map_mode.py plan` | `plan.json`: the readout catalogue, the genes in plan order, the shards, whether derive can set the cutoffs |
| run | `map_mode.py run` | `genes/`: one HDF5 file per gene, every element in reach × every readout (`map_mode.py:gene_registry` lists its datasets) |
| part | `map_build.py part` | `release/`: the campaign's parts and its catalogue |
| derive | `map_build.py derive` → `map_derive.py` | `release/`: element index, pair summary, quantiles, calibration, the link cutoffs, link files, schema and data dictionary, notices |

A release grows by campaigns, each a batch of genes added once: the published map is C1, and a test campaign's id
starts with `C0-` (only a test campaign accepts the failure hooks of `MAP_MODE_TEST_FAIL`). Its parts come in three
tiers: the pair scores (`tier1/`), each element's predicted activity (`tier2/`) and the field, every readout's
attribution on a 128 bp grid (`tier3/`); `bridge/` holds whole gene files of 20 genes of the first campaign.
`DATA_DICTIONARY.md` in each release describes every file.

### The comparator tables (`--comparators DIR`)

derive fills the link files' EncodeRE2G and ABC columns from `DIR/encode_re2g/<term>.tsv.gz` and
`DIR/abc/<term>.tsv.gz`: one gzipped, tab-separated table per biosample ontology term of the readouts (`:` written
`_`, for example `EFO_0002067.tsv.gz` for K562), header `chrom start end gene_id score`, 0-based half-open GRCh38
coordinates and GENCODE gene ids (a version suffix is ignored). A pair takes the largest score among its gene's
predictions that overlap its element in the readout's biosample; a biosample without a table gets "no call". Any
per-biosample element–gene prediction file, reduced to these five columns, fits. Each release's `catalog.json` records
the tables it read, by name and sha256.

The published map read ENCODE-rE2G's thresholded element–gene predictions from the ENCODE portal for 218 biosample
terms and the ABC predictions of Nasser et al. 2021 for 73 (lifted over from hg19 to GRCh38), with genes mapped to
GENCODE v50 ids. `configs/comparators_c1.tsv` lists each table: its source file and md5, the ABC cell type taken, and
the sha256 of the table derive read.

## Change the map

Copy `e2gmap/configs/map-ag-registry.yaml`, edit the copy, and run it with `--config`, a new `--out` and a
`--campaign` id of your own (without one, the links carry C1, the published map's id). Plan first: before any GPU
time it refuses an unknown key, a key map mode sets itself, a readout key (`region`, `tss_width`, `readout_tss_set`,
`readout_tss_file`) outside `readouts`, and any other value of a setting map mode computes one way only
(`map_mode.py:readout_thetas`). Engine settings that do not act on these two readouts or on input gradients, such as
`tss_major`, `readout_anchor`, `bin_overlap`, `out_of_window`, `seed` and the `ism_*` keys, are accepted and change
nothing in the map, though a later campaign, a resume or a `--cutoffs-from` copy must keep the release's values (part,
run and the cutoff check compare every engine setting).

| to change | how | what to know | code |
|---|---|---|---|
| the genes | `--genes FILE`: GENCODE v50 Ensembl gene ids, one per line (`#` lines skipped, a version suffix ignored) | any v50 gene with exons on chr1-22, X or Y; the published list is every `protein_coding` gene of `data/gencode_v50_tssdefs.json.gz` on those chromosomes (command below) | `map_mode.py:load_genes` |
| the elements | `map.registry`: a tab-separated BED file, gzipped or not: chrom, start, end, then optionally an id (not read), a name and a class (ENCODE SCREEN v4's columns: columns 5 and 6 are read as the name and the class, so a standard BED4 file, name in column 4, loses its names: put the name in column 5; a standard BED5 file, whose column 5 is a score, or BED6 file, whose column 6 is a strand, is refused: reorder it); `map.registry_label` names the set: set it for your own, since it is each element's `source` in the release and the default, `screen-ccre-v4`, names ENCODE SCREEN v4 | each element is scored at its midpoint against every gene whose window holds it; its width only sets the CRISPRi overlap code, the comparator overlap and the element class. The tested elements of `map.screen_elements` are always added and give the CRISPRi columns | `map_mode.py:Elements` |
| the CRISPRi screens | `map.screen_elements` (screen name: table) and `map.screen_truth` (table: the screen's biosample ontology terms), one entry in each | a gzipped table in the screens' format ([extending.md](../docs/extending.md#add-a-screen)) keyed on Ensembl `gene_id` (the map reads `chrom`, `enhancer_start`, `enhancer_end`, `enhancer_id`, `gene_id` and `significant`; a row without a `gene_id` reads not tested). Its tested elements join the elements, so a new screen needs a new run and release (part and run refuse another element table). derive gives it a column `crispri_<screen>` in `summary/pairs.parquet`, calibration curves and the CRISPRi column of its biosamples' link files; each of its genes keeps its per-base gradient in every readout of its biosamples (`screen_truth/` beside `genes/`, 16 MiB per readout before compression). The link cutoffs stay on `k562-crispri-screen` | `map_mode.py:Elements`, `map_derive.py:screens` |
| the readouts | `map.readout_ids` (ids from `plan.json`: `assay\|term\|life stage\|track`) or `run_map.py --readouts N`; `map.readout_unit: biosample` for one readout per biosample (then set each assay's `expect` to its `units`: 299 RNA-seq, 264 CAGE); `readouts.cage.tss_width` | the assays are fixed: RNA-seq over the gene's exons and CAGE over every annotated TSS (`map_mode.py:READOUTS`); keep each assay's K562 default readout, on which derive sets the link cutoffs | `map_mode.py:readout_catalog`, `map_mode.py:readout_positions` |
| the pooling | `gaussian_sigma` (one of the engine's values, `docs/parameters.md`) and `gaussian_truncate` | the element scores and the field use the same kernel | `map_mode.py:Field`, `score_eg.py:reduce_pair` |
| the element activity | `map.tier2_heads` and their track count `map.tier2_tracks` | each element's mean over the three 128 bp bins at its midpoint, in every track of those heads | `engine_seams.py:enh_span_bins` |
| the link cutoffs | `run_map.py --cutoffs-from CATALOG` (or `map_build.py derive --cutoffs-from`) reuses a release's `catalog.json` | set at 70% recall of the K562 screen's positives among the genes; the plan says whether these genes can set them. Copy them only from a release made with the same score settings and readouts (every engine setting, such as the kernel and `tss_width`, and the readout unit): derive applies a copied cutoff to every readout of its assay. `run_map.py` and derive refuse a release that records other settings | `map_derive.py:cutoffs`, `map_derive.py:copied_cutoffs` |
| the window | fixed: AlphaGenome's whole 1,048,576 bp input, centred on the gene's exon centroid | for a radius, filter `tier1/pairs` on `distance_to_tss` | `map_mode.py:Plan` |
| the attribution | fixed: input gradients, one backward pass per readout | `post()` turns each readout's (L, 4) input gradient into its divisors, element scores and field; another method supplies its own per-base map to that step | `map_mode.py:gene_registry`, `engine_seams.py:scalar_gradients` |
| the model and the annotation | fixed: AlphaGenome 1 and GENCODE v50, with the other engine settings of `map_mode.py:MAP_FIXED` | another model needs the methods of `engine_seams.py:BACKEND_NAMES` and a track-metadata table like `map_mode.py:track_metadata` | `engine_seams.py`, `map_mode.py:Machine` |

The published gene list, from the shipped annotation:

```bash
python3 -c "import gzip, json; d = json.load(gzip.open('data/gencode_v50_tssdefs.json.gz', 'rt')); c = {f'chr{i}' for i in list(range(1, 23)) + ['X', 'Y']}; print(*sorted(k.split('.')[0] for k, v in d.items() if v['type'] == 'protein_coding' and v['chrom'] in c), sep='\n')"
```

## What is here

| file | what it is |
|---|---|
| `run_map.py` | the whole pipeline on one machine |
| `map_mode.py`, `map_build.py`, `map_derive.py` | the map's plan and per-gene run, the build of a campaign's parts, and the derived products |
| `engine_seams.py` | what the map needs from the engine and the released engine lacks (the forward pass up to the embeddings, the heads at chosen positions, one backward pass per readout, a gene built from the annotation), attached without editing `score_eg.py` or `backend_alphagenome.py` |
| `tssset_genome.py` | the genome-wide TSS sets of the CAGE readout (`data/gencode_v50_genome_tss_sets.json`) |
| `configs/map-ag-registry.yaml`, `configs/NOTICE.txt` | the map's configuration, and the notice every release carries |
| `configs/comparators_c1.tsv` | the sources of the published map's comparator tables |
| `requirements.txt` | the map's environment |

Elsewhere in the repository: `scripts/build_genome_tss_sets.py` and `scripts/build_v50_canonical_tss.py` build the
map's TSS files in `data/` from GENCODE v50; `tests/test_map_mode.py`, `tests/test_map_seams.py` and
`tests/weights/check_map_mode.py` are the checks below.

**Checks.** `python3 tests/test_map_seams.py` (also in the base environment) and `python3 tests/test_map_mode.py` (about
8 minutes on 8 cores) run without weights: the seams build each screen gene exactly as `load_screen` does, and a toy
model runs plan, run, part and derive. With weights, `tests/weights/check_map_mode.py` checks on a real gene that map
mode's gradients and element scores equal the engine's single-readout path (relative difference below 1e-4), that the
field and the piece signals agree with them, and that the element activity's heads equal the model's own. A gene file's
datasets repeat between runs up to float32 round-off (`map_mode.py run --canary-ref` checks a job against a reference
gene file before it starts); its run attributes (timings, software versions, the code's commit) differ, and it records
no host, job or local path.

**Licence.** The map is computed with AlphaGenome: its files are AlphaGenome Output Derivatives under the AlphaGenome
Output Terms of Use, as `e2gmap/configs/NOTICE.txt` says (non-commercial use only; training machine-learning models
on them is restricted; no release under terms that conflict with them, such as CC BY or CC0). Every release carries
that notice, the terms' legend (`LEGALLY_BINDING_TERMS_OF_USE.txt`) and a copy of the terms. The code is under this
repository's MIT licence.
