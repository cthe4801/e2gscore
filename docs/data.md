# Data

Names: the K562 screen of Gschwind et al. is `gschwind`; the primary-astrocyte screen of Green et al. is `green`
(NHA in the preprint's tables, `nha` in the expert models' files and the AlphaGenome 2 tables).

Every input below is either rebuilt by a script in this repository (`--check` compares the rebuild with the shipped
file) or taken as given, with the source it comes from. Each source keeps its own terms; please cite the original
studies when you use their data.

## The CRISPRi screens

`inputs/` holds each screen's pair table: one row per tested enhancer–gene pair, with its binary outcome
(`significant`). The columns the engine and the evaluator read are specified in
[extending.md](extending.md#add-a-screen); some tables carry a few more.

| screen | pairs | used for |
|---|---|---|
| `gschwind` | 10,353 | the K562 benchmark of both papers |
| `green` | 2,307 | the astrocyte benchmark of the preprint |
| `fulco2019` | 4,777 | reproducing Avsec et al. (2021) |
| `gasperini2019` | 38,582 | reproducing Avsec et al. (2021) |
| `flowfish-plus` | 4,793 | a reconstruction of Linder et al. (2025)'s FlowFISH+ table (no shipped run: the reproductions read `flowfish-plus-authors`) |
| `gasperini2019-linder` | 78,309 | a reconstruction of Linder et al. (2025)'s Gasperini table (no shipped run: the reproductions read `gasperini2019-linder-authors`) |
| `flowfish-plus-authors` | 2,194 | Linder et al. (2025)'s own FlowFISH+ table (`gencode: linder2025`) |
| `gasperini2019-linder-authors` | 19,104 | Linder et al. (2025)'s own Gasperini table (`gencode: linder2025`) |

The K562 benchmark combines Gasperini et al. (2019; single-cell CRISPRi, 5,299 pairs), the Nasser et al. (2021)
compilation (Fulco et al. 2019 and 2016, Klann et al. 2017 and seven smaller studies; 3,751) and Schraivogel et al.
(2020; TAP-seq, 1,306). `significant` is its `Regulated` column: the perturbation significantly decreases the gene's
expression. Of the 9,885 negatives, 75 are significant increases and every non-significant pair had at least 80%
power to detect a 25% decrease. `inputs/gschwind.full10356.hg38.tsv.gz` is the benchmark as released, all 10,356
pairs in nine columns (an evaluation table, which the expert models and the preprint read);
`inputs/gschwind.hg38.tsv.gz`, the table the engine reads, holds the 10,353 whose genes GENCODE v50 has. The
astrocyte table is the 2,307-pair, power-filtered table Green et al.'s EGrf model is trained on (133 positives); a
model scores 2,303 of them, since PRR34-AS1 is absent from GENCODE v50.

Linder et al. (2025) provided, on request, the preprocessed pair tables and the gene annotation behind their
Fig. 4c,d and Supplementary Fig. 7b. They ship as received in `inputs/linder2025-authors/` (its
[README](../inputs/linder2025-authors/README.md) gives each file's sha256 and the derivation rules), and as the two
`*-authors` screens, read with their own annotation (`gencode: linder2025`).

Four further tables move the single TSS of each pair to another rule, as screens of their own
(`addons/tss_rules.py`); each keeps the screen's own TSS and distance as `tss_screen` and `distance_screen`:

| screen | table | TSS |
|---|---|---|
| `gschwind-mane`, `green-mane` | `inputs/{gschwind,green}.maneTSS.hg38.tsv.gz` | the MANE Select transcript's 5' end (GENCODE v50), else the Ensembl canonical TSS, else the screen's own TSS (2 genes in each table: transcripts match on the screen's own gene id, so the genes without a v50 transcript under that id keep it: LINC01033 and C9orf142/PAXX, whose ids v50 retired, and PRR34-AS1, which v50 lacks) |
| `gschwind-5p` | `inputs/gschwind.gene5pTSS.hg38.tsv.gz` | the 5' end of the GENCODE v32 gene record |
| `green-refseq` | `inputs/green.refseqTSS.hg38.tsv.gz` | the RefSeq collapsed TSS that ABC and ENCODE-rE2G use (7 of 1,054 genes keep the screen's TSS) |

The MANE tables also give the distance bins the preprint reports. The TSS-rule tables are read and written with
pandas, so their `effect_size` and `adjusted_p` are printed again through its float parser (last-digit differences,
about 1e-14 relative; integral values gain `.0`); only `tss` and `distance` change in substance. Some tables end
their lines with CRLF (`inputs/gschwind.full10356.hg38.tsv.gz`, `inputs/fulco2019.hg38.tsv.gz`,
`inputs/gasperini2019.hg38.tsv.gz` and the anchor tables): read them with a TSV parser.

## Sources

| data | source | built by |
|---|---|---|
| `inputs/epcrispr_benchmark_K562.tsv.gz` | `EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz` of [EngreitzLab/CRISPR_comparison](https://github.com/EngreitzLab/CRISPR_comparison) (commit and SHA-256 in the builder's docstring) | taken as given |
| `inputs/gschwind.full10356.hg38.tsv.gz` | the file above | `scripts/build_gschwind_full_table.py` |
| `inputs/gschwind.hg38.tsv.gz` | the same benchmark with the engine's columns and the RefSeq collapsed TSS; the 3 pairs whose genes GENCODE v50 lacks are left out | taken as given |
| `inputs/green.hg38.tsv.gz` | Green et al. (2026), `TrainingDataframe_Astrocytes.csv` of [Voineagulab/astrocyte_crispri](https://github.com/Voineagulab/astrocyte_crispri) (commit and SHA-256 in the builder's docstring) | `scripts/build_green_table.py` |
| `inputs/*.maneTSS.*`, `inputs/*.gene5pTSS.*`, `inputs/*.refseqTSS.*` | the screen tables, GENCODE v50 and v32, and ABC's `CollapsedGeneBounds.hg38.TSS500bp.bed` (URLs in the builders' docstrings) | `scripts/build_screen_mane_table.py`, `scripts/build_screen_tss_variant_table.py` |
| `inputs/fulco2019.hg38.tsv.gz` | Fulco et al. (2019), *Nature Genetics*, supplementary tables, lifted to hg38 | taken as given; `inputs/avsec2021_build_summary.json` records the rules and what was dropped |
| `inputs/gasperini2019.hg38.tsv.gz`, `inputs/gasperini2019-linder.hg38.tsv.gz` | Gasperini et al. (2019), *Cell*, GEO GSE120861, filtered as Avsec et al. (2021) and as Linder et al. (2025) did | taken as given; `inputs/avsec2021_build_summary.json`, `inputs/linder2025_build_summary.json` |
| `inputs/flowfish-plus.hg38.tsv.gz` | Nasser et al. (2021), *Nature*, CRISPRi-FlowFISH data | taken as given; `inputs/linder2025_build_summary.json` |
| `inputs/linder2025-authors/` and the two `*-authors` tables | provided on request by the authors of Linder et al. (2025), *Nature Genetics* | as received; the tables' rules in `inputs/linder2025_authors_build_summary.json` |
| `inputs/screen_ccres_v4.GRCh38.bed.gz` | the ENCODE SCREEN v4 registry of candidate cis-regulatory elements, GRCh38 (2,348,854 elements; the map's elements) | taken as given |
| `inputs/map_genes_c1.txt` | every protein-coding gene of `data/gencode_v50_tssdefs.json.gz` on chr1-22, X and Y (the map's genes) | the command in [e2gmap/README.md](../e2gmap/README.md#change-the-map) |
| `data/gencode_*_tssdefs.json.gz`, `data/gencode_*_exon_spans.json.gz` | each gene's transcript starts and merged exons in GENCODE releases 32, 41, 46 and 50, and in the Linder et al. (2025) authors' annotation (`linder2025`) | taken as given |
| `data/gencode_v50_{gschwind,green}_tss_sets.json` | GENCODE v50's `gencode.v50.annotation.gtf.gz`: the TSS sets of `readout_tss_set: protein-coding` | `scripts/build_screen_tss_sets.py` |
| `data/gencode_v50_genome_tss_sets.json`, `data/gencode_v50_canonical_tss.json` | GENCODE v50: the map's TSS sets and one TSS per gene | `scripts/build_genome_tss_sets.py`, `scripts/build_v50_canonical_tss.py` |
| `data/anchors/` | each gene's major TSS per model and screen, from the model's predicted CAGE (`pred`) or measured FANTOM5 CAGE (`meas`, from the ten CTSS files `scripts/tss_piece_lib.py` lists), passed with `--anchors` | `scripts/tss_piece_cache.py`, `tss_piece_measured.py`, `tss_piece_anchors.py` |
| `data/enformer_major_tss.{fulco,gasperini}.tsv.gz` | the workshop paper's Enformer major-TSS anchors, computed once with Enformer by the rule in their header (GENCODE v32 candidate TSSs; K562 CAGE tracks 4828 and 5111 summed over the 3 central output bins; Gasperini in fp16) and passed with `--anchors` | taken as given |
| `data/cerberus_targets_human.txt` | Cerberus's track table, `releases/cerberus/targets_human.txt` of [calico/baskerville](https://github.com/calico/baskerville) at commit 34bfe56, under the Apache License 2.0 (`licenses/baskerville-Apache-2.0.txt`), so the model registers without its weights | taken as given |
| `data/baselines/` | ENCODE K562 DNase-seq ENCFF860XAE, H3K27ac ENCFF790GFL and Hi-C ENCFF621AIY through the ABC pipeline | [baselines.md](baselines.md) |
| `experts/comparators/inputs/` | the expert models' feature tables, from the public files `experts/e2g/sources.py` pins (karbalayghareh/ENCODE-E2G; Green et al. (2026), Voineagulab/astrocyte_crispri); the refit reads the screens from `inputs/gschwind.full10356.hg38.tsv.gz` and `inputs/green.hg38.tsv.gz` | `experts/comparators/prepare_inputs.py` |
| `e2gmap/configs/comparators_c1.tsv` | the sources of the published map's ENCODE-rE2G and ABC comparator tables, with their md5 and sha256 | taken as given |

`data/enformer_major_tss.fulco.tsv.gz` does not record `use_tf_gamma`, so `score.py` warns that it may not match
the scoring model; the ledger's Fulco rows, and the tables they produced, use this file. Without `--anchors` the
engine picks the major TSS from one output bin per candidate TSS, which is not the rule of these two files. In them
`n_candidate_tss` counts candidate TSSs and `offset_from_5p_bp` is measured from the lowest coordinate; in
`data/anchors/` they count TSS pieces and are strand-aware.

The Eulerian dinucleotide shuffle in `score_eg.py` (`ism_mode: eulerian-dinuc-shuffle`) is taken verbatim from
kundajelab/deeplift, under that project's MIT licence (in `LICENSE`).
