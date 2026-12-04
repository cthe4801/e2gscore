# NTv3 outputs in this repository

The files below hold, or are computed from, outputs of InstaDeep's NTv3 (`InstaDeepAI/NTv3_tracks_1mb`, run here
with the authors' own PyTorch modules and weights; `backend_ntv3.py`). They are **Output** of the Licenced Model under
the [InstaDeep Open Model Licence](https://huggingface.co/InstaDeepAI/NTv3_tracks_1mb), not under this repository's MIT
licence: they may be published, shared and adapted **solely for Non-Commercial Purposes**, they remain InstaDeep's
property, and the licence's use restrictions (no Commercial Purpose; no training of commercial models similar to NTv3
on them; models distilled from them must be non-commercial and open-sourced under the same licence) apply to them.

**Modifications made to the Output.** None of the files holds raw NTv3 predictions. Each score is an enhancer–gene
attribution computed from NTv3's predicted tracks by `score_eg.py` under the protocol in the file's manifest (input
gradients or in-silico mutagenesis of a gene's predicted readout, pooled over the enhancer); the tables whose
`reproducing.tsv` note derives them from a run (`run: ...; then: ...`) reduce an ISM run to one statistic or read it
at promoters only.

## Files

- `scores/preprint/astrocytes/green-ism-ntv3-gm-alltss-allSTAT-A-log_abs_diff-promoters.manifest.json`
- `scores/preprint/astrocytes/green-ism-ntv3-gm-alltss-allSTAT-A-log_abs_diff-promoters.scores.tsv.gz`
- `scores/preprint/astrocytes/green-ism-ntv3-gm-rnaSTAT-A-log_abs_diff.manifest.json`
- `scores/preprint/astrocytes/green-ism-ntv3-gm-rnaSTAT-A-log_abs_diff.scores.tsv.gz`
- `scores/preprint/astrocytes/green-ism-ntv3-st-cage-maneSTAT-A-log_abs_diff.manifest.json`
- `scores/preprint/astrocytes/green-ism-ntv3-st-cage-maneSTAT-A-log_abs_diff.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ntv3-cage-mane.manifest.json`
- `scores/preprint/astrocytes/green-t1-ntv3-cage-mane.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ntv3-gm-alltss-all-promoters.manifest.json`
- `scores/preprint/astrocytes/green-t1-ntv3-gm-alltss-all-promoters.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ntv3-rna.manifest.json`
- `scores/preprint/astrocytes/green-t1-ntv3-rna.scores.tsv.gz`
- `scores/preprint/k562/gschwind-ism-ntv3-gm-alltss-allSTAT-A-log_abs_diff-promoters.manifest.json`
- `scores/preprint/k562/gschwind-ism-ntv3-gm-alltss-allSTAT-A-log_abs_diff-promoters.scores.tsv.gz`
- `scores/preprint/k562/gschwind-ism-ntv3-gm-rnaSTAT-A-log_abs_diff.manifest.json`
- `scores/preprint/k562/gschwind-ism-ntv3-gm-rnaSTAT-A-log_abs_diff.scores.tsv.gz`
- `scores/preprint/k562/gschwind-ism-ntv3-st-cage-maneSTAT10A-log_abs_diff.manifest.json`
- `scores/preprint/k562/gschwind-ism-ntv3-st-cage-maneSTAT10A-log_abs_diff.scores.tsv.gz`
- `scores/preprint/k562/gschwind-t1-ntv3-cage-mane.manifest.json`
- `scores/preprint/k562/gschwind-t1-ntv3-cage-mane.scores.tsv.gz`
- `scores/preprint/k562/gschwind-t1-ntv3-gm-alltss-all-promoters.manifest.json`
- `scores/preprint/k562/gschwind-t1-ntv3-gm-alltss-all-promoters.scores.tsv.gz`
- `scores/preprint/k562/gschwind-t1-ntv3-rna.manifest.json`
- `scores/preprint/k562/gschwind-t1-ntv3-rna.scores.tsv.gz`

## The Python package

`e2gscore/catalog.py` holds NTv3's default cutoffs, computed from its scores and the K562 CRISPRi screen.
