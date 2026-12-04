# AlphaGenome outputs in this repository

The files below hold, or are computed from, predictions of Google DeepMind's AlphaGenome (run here through the
`alphagenome-pytorch` port with locally converted weights). They are **AlphaGenome Output Derivatives**, provided
under and subject to the [AlphaGenome Output Terms of Use](http://deepmind.google.com/science/alphagenome/output-terms),
not under this repository's MIT licence. By using them you agree to those terms; see
`LEGALLY_BINDING_TERMS_OF_USE.txt`, and `licenses/AlphaGenome-Output-Terms-of-Use.pdf` for a copy of the terms.
Among other things, the terms permit non-commercial use only and restrict training machine-learning models on these
files (see the terms).

**Modifications made to the Output.** None of the files holds raw AlphaGenome predictions. Each score is an
enhancer–gene attribution computed from AlphaGenome's predicted K562 tracks (the cell-type controls read others:
NA1 every CAGE sample, UA0 to UA9 one random non-K562 CAGE sample each) by `score_eg.py` under the protocol in the
file's manifest: an input-gradient or in-silico-mutagenesis (ISM) response of a gene's predicted readout, pooled
over the enhancer and normalised as configured; the ISM tables marked `(derived)` in `reproducing.tsv` reduce the
stored per-shuffle responses to another statistic.

## Files

- `scores/avsec2026/avsec2026-alphagenome-gradient-gschwind.scores.tsv.gz`
- `scores/avsec2026/avsec2026-alphagenome-ism-gschwind.scores.tsv.gz`
- `scores/unified-t1/unified-t1-A10g-alphagenome-gene-midpoint-procap-genetssreadout.scores.tsv.gz`
- `scores/unified-t1/unified-t1-A11-alphagenome-gene-midpoint-rnaseq-logscalar.scores.tsv.gz`
- `scores/unified-t1/unified-t1-A12-alphagenome-single-tss-procap-logscalar.scores.tsv.gz`
- `scores/unified-t1/unified-t1-A3-alphagenome-single-tss.scores.tsv.gz`
- `scores/unified-t1/unified-t1-A4g-alphagenome-gene-midpoint-genetssreadout.scores.tsv.gz`
- `scores/unified-t1/unified-t1-A5-alphagenome-single-tss-rnaseq.scores.tsv.gz`
- `scores/unified-t1/unified-t1-A6-alphagenome-gene-midpoint-rnaseq.scores.tsv.gz`
- `scores/unified-t1/unified-t1-A8-alphagenome-single-tss-procap.scores.tsv.gz`
- `scores/unified-t1/unified-t1-A9-alphagenome-single-tss-logscalar.scores.tsv.gz`
- `scores/unified-t1/unified-t1-G3-alphagenome-single-tss-ism.scores.tsv.gz`
- `scores/unified-t1/unified-t1-G3F-alphagenome-gene-midpoint-rnaseq-tssnull-ism-eulerian.scores.tsv.gz`
- `scores/unified-t1/unified-t1-G3FSTAT-A-abs_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-G3FSTAT-A-abs_mean_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-G3FSTAT-A-abs_mean_rel_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-G3FSTAT-A-log_abs_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-G3FSTAT-A-log_mean_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-G3FSTAT-A-rel_abs_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-G3P-alphagenome-single-tss-procap-ism-eulerian.scores.tsv.gz`
- `scores/unified-t1/unified-t1-G3PSTAT-A-abs_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-G3PSTAT-A-abs_mean_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-G3PSTAT-A-abs_mean_rel_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-G3PSTAT-A-log_abs_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-G3PSTAT-A-log_mean_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-G3PSTAT-A-rel_abs_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-M1-alphagenome-ism-eulerian-dinuc.scores.tsv.gz`
- `scores/unified-t1/unified-t1-M1A-seed1-alphagenome-ism-eulerian-dinuc.scores.tsv.gz`
- `scores/unified-t1/unified-t1-M1STAT10A-abs_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-M1STAT10A-abs_mean_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-M1STAT10A-abs_mean_rel_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-M1STAT10A-log_abs_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-M1STAT10A-log_mean_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-M1STAT10A-rel_abs_diff.scores.tsv.gz`
- `scores/unified-t1/unified-t1-M2-alphagenome-ism-mononuc.scores.tsv.gz`
- `scores/unified-t1/unified-t1-M3-alphagenome-ism-random-replace.scores.tsv.gz`
- `scores/unified-t1/unified-t1-M4-alphagenome-ism-zero-replace.scores.tsv.gz`
- `scores/unified-t1/unified-t1-M5-alphagenome-ism-genomic-replace.scores.tsv.gz`
- `scores/unified-t1/unified-t1-NA1-alphagenome-single-tss-agnostic.scores.tsv.gz`
- `scores/unified-t1/unified-t1-UA0-alphagenome-single-tss-rand1-s0.scores.tsv.gz`
- `scores/unified-t1/unified-t1-UA1-alphagenome-single-tss-rand1-s1.scores.tsv.gz`
- `scores/unified-t1/unified-t1-UA2-alphagenome-single-tss-rand1-s2.scores.tsv.gz`
- `scores/unified-t1/unified-t1-UA3-alphagenome-single-tss-rand1-s3.scores.tsv.gz`
- `scores/unified-t1/unified-t1-UA4-alphagenome-single-tss-rand1-s4.scores.tsv.gz`
- `scores/unified-t1/unified-t1-UA5-alphagenome-single-tss-rand1-s5.scores.tsv.gz`
- `scores/unified-t1/unified-t1-UA6-alphagenome-single-tss-rand1-s6.scores.tsv.gz`
- `scores/unified-t1/unified-t1-UA7-alphagenome-single-tss-rand1-s7.scores.tsv.gz`
- `scores/unified-t1/unified-t1-UA8-alphagenome-single-tss-rand1-s8.scores.tsv.gz`
- `scores/unified-t1/unified-t1-UA9-alphagenome-single-tss-rand1-s9.scores.tsv.gz`
- the manifests beside the tables above (`*.manifest.json`)

## Files of the preprint

AlphaGenome 1 scores are computed as above (K562 or astrocyte tracks); the AlphaGenome 1 tables whose
`reproducing.tsv` note derives them from a run (`run: ...; then: ...`) reduce an ISM run to one statistic or read it
at promoters only. AlphaGenome 2 scores
(`scores/preprint/alphagenome2/`) come from DeepMind's AlphaGenome API: each is DeepMind's own
`enhancer_scoring.score_enhancers` value of an element, computed from the API's input gradients of a gene's predicted
RNA-seq or single-cell expression (`scripts/alphagenome2/`). The AlphaGenome-predicted major-TSS anchors
(`data/anchors/alphagenome.pred.*`) pick each gene's TSS with the highest predicted CAGE.

- `data/anchors/alphagenome.pred.major_tss.green.astrocytes.tsv.gz`
- `data/anchors/alphagenome.pred.major_tss.gschwind.k562.tsv.gz`
- `scores/preprint/alphagenome2/ag2_scores_k562.scores.tsv.gz`
- `scores/preprint/alphagenome2/ag2_scores_nha.scores.tsv.gz`
- `scores/preprint/astrocytes/green-ism-ag-gm-alltss-allSTAT-A-abs_diff-promoters.manifest.json`
- `scores/preprint/astrocytes/green-ism-ag-gm-alltss-allSTAT-A-abs_diff-promoters.scores.tsv.gz`
- `scores/preprint/astrocytes/green-ism-ag-gm-alltss-allSTAT-A-log_abs_diff-promoters.manifest.json`
- `scores/preprint/astrocytes/green-ism-ag-gm-alltss-allSTAT-A-log_abs_diff-promoters.scores.tsv.gz`
- `scores/preprint/astrocytes/green-ism-ag-gm-alltss-allSTAT-A-rel_abs_diff-promoters.manifest.json`
- `scores/preprint/astrocytes/green-ism-ag-gm-alltss-allSTAT-A-rel_abs_diff-promoters.scores.tsv.gz`
- `scores/preprint/astrocytes/green-ism-ag-gm-rnaSTAT-A-abs_diff.manifest.json`
- `scores/preprint/astrocytes/green-ism-ag-gm-rnaSTAT-A-abs_diff.scores.tsv.gz`
- `scores/preprint/astrocytes/green-ism-ag-gm-rnaSTAT-A-log_abs_diff.manifest.json`
- `scores/preprint/astrocytes/green-ism-ag-gm-rnaSTAT-A-log_abs_diff.scores.tsv.gz`
- `scores/preprint/astrocytes/green-ism-ag-gm-rnaSTAT-A-rel_abs_diff.manifest.json`
- `scores/preprint/astrocytes/green-ism-ag-gm-rnaSTAT-A-rel_abs_diff.scores.tsv.gz`
- `scores/preprint/astrocytes/green-ism-ag-st-cage-maneSTAT-A-abs_diff.manifest.json`
- `scores/preprint/astrocytes/green-ism-ag-st-cage-maneSTAT-A-abs_diff.scores.tsv.gz`
- `scores/preprint/astrocytes/green-ism-ag-st-cage-maneSTAT-A-log_abs_diff.manifest.json`
- `scores/preprint/astrocytes/green-ism-ag-st-cage-maneSTAT-A-log_abs_diff.scores.tsv.gz`
- `scores/preprint/astrocytes/green-ism-ag-st-cage-maneSTAT-A-rel_abs_diff.manifest.json`
- `scores/preprint/astrocytes/green-ism-ag-st-cage-maneSTAT-A-rel_abs_diff.scores.tsv.gz`
- `scores/preprint/astrocytes/green-p3-ag-gm-rna.manifest.json`
- `scores/preprint/astrocytes/green-p3-ag-gm-rna.scores.tsv.gz`
- `scores/preprint/astrocytes/green-p3-ag-st-cage-mane.manifest.json`
- `scores/preprint/astrocytes/green-p3-ag-st-cage-mane.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ag-cage-mane-tw128.manifest.json`
- `scores/preprint/astrocytes/green-t1-ag-cage-mane-tw128.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ag-cage-mane-tw640.manifest.json`
- `scores/preprint/astrocytes/green-t1-ag-cage-mane-tw640.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ag-cage-mane.manifest.json`
- `scores/preprint/astrocytes/green-t1-ag-cage-mane.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ag-cage-measmajor.manifest.json`
- `scores/preprint/astrocytes/green-t1-ag-cage-measmajor.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ag-cage-predmajor.manifest.json`
- `scores/preprint/astrocytes/green-t1-ag-cage-predmajor.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ag-cage-refseq.manifest.json`
- `scores/preprint/astrocytes/green-t1-ag-cage-refseq.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ag-cage.manifest.json`
- `scores/preprint/astrocytes/green-t1-ag-cage.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ag-gm-alltss-all-nolog.manifest.json`
- `scores/preprint/astrocytes/green-t1-ag-gm-alltss-all-nolog.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ag-gm-alltss-all-tw128.manifest.json`
- `scores/preprint/astrocytes/green-t1-ag-gm-alltss-all-tw128.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ag-gm-alltss-all-tw640.manifest.json`
- `scores/preprint/astrocytes/green-t1-ag-gm-alltss-all-tw640.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ag-gm-alltss-all.manifest.json`
- `scores/preprint/astrocytes/green-t1-ag-gm-alltss-all.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ag-gm-cage-tssreadout-mane.manifest.json`
- `scores/preprint/astrocytes/green-t1-ag-gm-cage-tssreadout-mane.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ag-rna.manifest.json`
- `scores/preprint/astrocytes/green-t1-ag-rna.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ag-st-alltss-mane.manifest.json`
- `scores/preprint/astrocytes/green-t1-ag-st-alltss-mane.scores.tsv.gz`
- `scores/preprint/astrocytes/green-t1-ag-st-rna-mane.manifest.json`
- `scores/preprint/astrocytes/green-t1-ag-st-rna-mane.scores.tsv.gz`
- `scores/preprint/k562/gschwind-ism-ag-gm-alltss-allSTAT-A-abs_diff-promoters.manifest.json`
- `scores/preprint/k562/gschwind-ism-ag-gm-alltss-allSTAT-A-abs_diff-promoters.scores.tsv.gz`
- `scores/preprint/k562/gschwind-ism-ag-gm-alltss-allSTAT-A-log_abs_diff-promoters.manifest.json`
- `scores/preprint/k562/gschwind-ism-ag-gm-alltss-allSTAT-A-log_abs_diff-promoters.scores.tsv.gz`
- `scores/preprint/k562/gschwind-ism-ag-gm-alltss-allSTAT-A-rel_abs_diff-promoters.manifest.json`
- `scores/preprint/k562/gschwind-ism-ag-gm-alltss-allSTAT-A-rel_abs_diff-promoters.scores.tsv.gz`
- `scores/preprint/k562/gschwind-ism-ag-st-cage-maneSTAT10A-abs_diff.manifest.json`
- `scores/preprint/k562/gschwind-ism-ag-st-cage-maneSTAT10A-abs_diff.scores.tsv.gz`
- `scores/preprint/k562/gschwind-ism-ag-st-cage-maneSTAT10A-log_abs_diff.manifest.json`
- `scores/preprint/k562/gschwind-ism-ag-st-cage-maneSTAT10A-log_abs_diff.scores.tsv.gz`
- `scores/preprint/k562/gschwind-ism-ag-st-cage-maneSTAT10A-rel_abs_diff.manifest.json`
- `scores/preprint/k562/gschwind-ism-ag-st-cage-maneSTAT10A-rel_abs_diff.scores.tsv.gz`
- `scores/preprint/k562/gschwind-t1-ag-cage-5p.manifest.json`
- `scores/preprint/k562/gschwind-t1-ag-cage-5p.scores.tsv.gz`
- `scores/preprint/k562/gschwind-t1-ag-cage-mane-tw128.manifest.json`
- `scores/preprint/k562/gschwind-t1-ag-cage-mane-tw128.scores.tsv.gz`
- `scores/preprint/k562/gschwind-t1-ag-cage-mane-tw640.manifest.json`
- `scores/preprint/k562/gschwind-t1-ag-cage-mane-tw640.scores.tsv.gz`
- `scores/preprint/k562/gschwind-t1-ag-cage-mane.manifest.json`
- `scores/preprint/k562/gschwind-t1-ag-cage-mane.scores.tsv.gz`
- `scores/preprint/k562/gschwind-t1-ag-cage-measmajor.manifest.json`
- `scores/preprint/k562/gschwind-t1-ag-cage-measmajor.scores.tsv.gz`
- `scores/preprint/k562/gschwind-t1-ag-cage-predmajor.manifest.json`
- `scores/preprint/k562/gschwind-t1-ag-cage-predmajor.scores.tsv.gz`
- `scores/preprint/k562/gschwind-t1-ag-gm-alltss-all-nolog.manifest.json`
- `scores/preprint/k562/gschwind-t1-ag-gm-alltss-all-nolog.scores.tsv.gz`
- `scores/preprint/k562/gschwind-t1-ag-gm-alltss-all-tw128.manifest.json`
- `scores/preprint/k562/gschwind-t1-ag-gm-alltss-all-tw128.scores.tsv.gz`
- `scores/preprint/k562/gschwind-t1-ag-gm-alltss-all-tw640.manifest.json`
- `scores/preprint/k562/gschwind-t1-ag-gm-alltss-all-tw640.scores.tsv.gz`
- `scores/preprint/k562/gschwind-t1-ag-gm-alltss-all.manifest.json`
- `scores/preprint/k562/gschwind-t1-ag-gm-alltss-all.scores.tsv.gz`
- `scores/preprint/k562/gschwind-t1-ag-gm-cage-tssreadout-mane.manifest.json`
- `scores/preprint/k562/gschwind-t1-ag-gm-cage-tssreadout-mane.scores.tsv.gz`
- `scores/preprint/k562/gschwind-t1-ag-st-alltss-mane.manifest.json`
- `scores/preprint/k562/gschwind-t1-ag-st-alltss-mane.scores.tsv.gz`
- `scores/preprint/k562/gschwind-t1-ag-st-rna-mane.manifest.json`
- `scores/preprint/k562/gschwind-t1-ag-st-rna-mane.scores.tsv.gz`
- `scores/preprint/k562/unified-t1-A3-alphagenome-single-tss-mane.manifest.json`
- `scores/preprint/k562/unified-t1-A3-alphagenome-single-tss-mane.scores.tsv.gz`

## The Python package

`e2gscore/catalog.py` holds AlphaGenome 1 and 2's default cutoffs, computed from their scores and the K562 CRISPRi screen, and
`e2gscore/data/tracks/alphagenome*.tsv` names AlphaGenome's samples. `e2gscore/NOTICE.md` is the package's own notice.
