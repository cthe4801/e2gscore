# Score tables of the preprint

One gzipped TSV per table, one row per tested enhancer–gene pair, in the screen's order; the columns are those of
[docs/scoring.md](../../docs/scoring.md#output), except where the folder table says otherwise. Beside each table an
E2GScore run produced, `<name>.manifest.json` holds what the run recorded, and its row in
[`reproducing.tsv`](../../reproducing.tsv) is the recipe: the config and overrides that produce it, the figures and
tables that use it, and how a derived table was derived ([docs/rerun.md](../../docs/rerun.md)). Each config in
`configs/preprint/` describes its protocol in words (`_comment`).

| folder | what it holds |
|---|---|
| `k562/` | E2GScore runs on the K562 screen (Gschwind et al.) |
| `astrocytes/` | E2GScore runs on the primary-astrocyte screen (Green et al.) |
| `experts/` | the expert models: ENCODE-rE2G and EGrf refit with hold-one-chromosome-out cross-validation (`experts/`), and ABC. The refits (`*-hoco`) have only `gene`, `enhancer`, `score` and `in_window` and name no screen: evaluate them with `--screen` |
| `alphagenome2/` | AlphaGenome 2 through DeepMind's API (`scripts/alphagenome2/`): one table per screen, with a score column and an `in_window_<column>` per readout (`ag2-rna`, `ag2-sc`, and on the astrocyte screen their `-norm` versions); the tables name no screen: evaluate one with `--column`, and the astrocyte table also with `--screen green` |
| `reproductions/` | reproductions of published protocols that differ from the workshop paper's tables (Avsec et al. 2021; Linder et al. 2025, other ISM statistics); some have no `in_window`; a name is its config's, with `.fixed16c` for `bin_overlap: fixed` (round(2,000 / 128) = 16 tokens around the element's midpoint), `.signed` for the signed mean over an ISM run's draws (`signed_mean`, which version 1 of the preprint reads) or `.abs-signed` for its absolute value, the statistic of Linder et al.'s released notebooks (`abs_signed_mean`); `ism_gen_seed0` and `ism_gasperini_genrep` are `avsec2021-enformer-ism-fulco2019` and `avsec2021-enformer-ism-gasperini2019` with `ism_mode: genomic-replace` |

The preprint also reads tables of the workshop paper, in `scores/` (their `reproducing.tsv` rows say `both`).

## How the names read

`<screen>-<protocol>-<model>[-<window>]-<readout>[-<variant>]`, for example `green-t1-ag-cage-mane` = astrocyte
screen, input gradients under the preprint's protocol, AlphaGenome 1, CAGE at the MANE Select TSS. An ISM statistic
attaches without a hyphen (`...-rnaSTAT-A-log_abs_diff`).

| part | values |
|---|---|
| screen | `gschwind` K562 · `green` astrocytes (NHA in the preprint's tables; `nha` in the expert models' and AlphaGenome 2's tables) |
| protocol | `t1` input gradients under the preprint's protocol (a log-scale readout, mostly with `normalise: none`) · `p3` input gradients under the workshop paper's matched protocol (linear readout, `normalise: global`) · `ism` in-silico mutagenesis |
| model | `enf` Enformer · `brz` Borzoi · `flz` Flashzoi · `cbr` Cerberus · `ntv3` NTv3 · `ag` AlphaGenome 1 |
| window | `st` centred on the single TSS (the default for CAGE@TSS) · `gm` centred on the gene's midpoint (the default for RNA-seq@exons) |
| readout | `cage` CAGE@TSS at the screen's own TSS · `cage-mane` at the MANE Select TSS · `cage-5p` at the 5' end of the GENCODE v32 gene · `cage-refseq` at the RefSeq collapsed TSS · `cage-measmajor` / `cage-predmajor` at the TSS with the highest measured / predicted CAGE (`data/anchors/`) · `alltss-all` CAGE summed over every transcript start (CAGE@every TSS) · `alltss-mane` the same, the window centred on the MANE Select TSS · `cage-tssreadout-mane` CAGE read at the MANE Select TSS of a gene-midpoint window · `rna` RNA-seq over the gene's exons · `rna-mane` the same, the window centred on the MANE Select TSS |
| variant | `-none-rafter` `normalise: none` and `replicate_abs_order: after` (the mean over replicates taken before the absolute value) · `-nolog` a linear readout · `-tw128` / `-tw640` CAGE read over 128 or 640 bp at each TSS (`tss_width`; 384 otherwise) · `-promoters` CAGE@every TSS read at promoters only (a gene with no annotated TSS in the predicted region scores 0) · `STAT-A-<statistic>` an ISM run reduced to one statistic (`log_abs_diff`, `abs_diff`, `rel_abs_diff`) on the gene's strand · `STAT10A-` the same over ten shuffles, five at each of two seeds · `-2g` the run of this protocol that Supplementary Tables 2g-1 and 2g-2 read |

`unified-t1-*` tables are runs named in the workshop paper's scheme (`A1w` Enformer, `A2wR` Borzoi, `A3` AlphaGenome;
`S2n`/`S3n` the readout-normalisation arms), here at the preprint's TSS rules (`-mane`, `-5p`) or with its new
models. The protocol, not the name, is authoritative: `python3 score.py --config <config> --print-config`.
