# Licences and sources of the e2gscore package

The code is under the MIT licence. These parts, and the scores you compute with some models, are not.

**AlphaGenome.** The default cutoffs and the accuracy of AlphaGenome 1 and 2 (`catalog.py`) were computed from AlphaGenome's
predictions and CRISPRi screens, and `data/tracks/alphagenome*.tsv` names AlphaGenome's samples as DeepMind does. They are provided under and
subject to the [AlphaGenome Output Terms of Use](http://deepmind.google.com/science/alphagenome/output-terms), which allow
non-commercial use only and restrict training machine-learning models on them. A copy is in the folder `licenses`. Scores that you
compute with AlphaGenome are subject to the terms you accepted to use it.

**NTv3.** Its default cutoffs and accuracy were computed from NTv3's predictions, which are under InstaDeep's licence for the model:
non-commercial use only. So are the scores you compute with it.

**Borzoi and Cerberus.** Their track tables come from Calico's `borzoi` and `baskerville` repositories (Apache License 2.0; a copy is
in `licenses`).

**Samples, genes and names.** GENCODE, HGNC, ENCODE, FANTOM5 (CC BY 4.0), GTEx, Cellosaurus (CC BY 4.0), and the Cell Ontology,
Uberon, EFO and CLO. The organs follow the order of the Human Protein Atlas.
