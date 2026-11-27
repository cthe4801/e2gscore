#!/usr/bin/env python3
"""
tss_rules.py -- the two benchmark screens with the single TSS moved to another rule, registered with score_eg at import
(score.py imports it).

    gschwind-mane   K562 (Gschwind et al.) at the MANE Select TSS          inputs/gschwind.maneTSS.hg38.tsv
    green-mane      astrocytes (Green et al.) at the MANE Select TSS       inputs/green.maneTSS.hg38.tsv
    gschwind-5p     K562 at the 5' end of the GENCODE v32 gene record      inputs/gschwind.gene5pTSS.hg38.tsv
    green-refseq    astrocytes at the RefSeq collapsed TSS of ABC and ENCODE-rE2G   inputs/green.refseqTSS.hg38.tsv

Each is the screen's own table with the same rows, labels and `gene_id` keys and the `tss` and `distance` columns moved
to the rule's TSS (the MANE tables: the MANE Select transcript's 5' end in GENCODE v50, else the Ensembl canonical TSS,
else the screen's own TSS; for the K562 screen 2,094, 15 and 2 genes, for the astrocyte screen 1,039, 13 and 2).
Transcripts are matched on the screen's own gene id, so the screen's TSS stays where GENCODE v50 has no transcript
under that id: LINC01033 and C9orf142/PAXX, whose ids v50 retired (the engine reads them under their reissued ids),
and PRR34-AS1, which v50 lacks. The screen's own TSS stays in the table as `tss_screen` / `distance_screen`, which
load_screen() does not read. `load_screen()` reads `provided_tss` from `tss`, so under `anchor: single-tss` and
`readout_anchor: window-centre` both the window centre and the readout follow the rule.
The K562 screen's own rule is the RefSeq collapsed TSS of ABC and ENCODE-rE2G and the astrocyte screen's the 5'-most
GENCODE v32 TSS, so with these four every screen can be read at each of the three rules.
scripts/build_screen_mane_table.py builds the MANE tables, scripts/build_screen_tss_variant_table.py the 5' and RefSeq
tables.

Each is one registry.register_screen: SCREEN_TABLES gives load_screen() the table, and the choice-typed `screen`
parameter is extended so that validate() accepts the name. Otherwise the name only labels output rows: the track sets
key on (assay, cell_type), the gene-ID aliases on gene id, and `readout_tss_set: protein-coding` reads the TSS sets of
the screen the rule's name starts with (same genes), so a new rule's suffix also goes into readout_tss_set.TSS_RULES.
Labels and distance bins for evaluation come from the standard tables, so a rule's arm and the screen's own arm are
compared on one cohort.
"""
import registry as R

SCREENS = {"green-mane": "inputs/green.maneTSS.hg38.tsv",
           "gschwind-mane": "inputs/gschwind.maneTSS.hg38.tsv",
           "gschwind-5p": "inputs/gschwind.gene5pTSS.hg38.tsv",
           "green-refseq": "inputs/green.refseqTSS.hg38.tsv"}
for _s, _rel in SCREENS.items():
    R.register_screen(_s, _rel)

