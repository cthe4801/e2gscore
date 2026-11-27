"""The expert models: which features each one uses, and how each one is fit.

ENCODE-rE2G (Gschwind et al., Nature 2026; EngreitzLab/ENCODE_rE2G v1.0.0)
    logistic regression on log(|x| + 0.01) features, no regularisation. Two feature sets:
    rE2G-DNase (8 features, DNase-seq + averaged Hi-C) and rE2G-extended (44 of its 45 features;
    `numCandidateEnhGene` is not in the published extended CRISPRi feature table).
EGrf (Green et al.; Voineagulab/astrocyte_crispri RunRFmodels.R)
    random forest, 1,000 trees. EGrf = 7 features (ATAC-seq in astrocytes, DNase-seq in K562);
    EGrf-extended (K562 only) = EGrf + 3 K562 features (Hi-C contact, EP300, promoter activity).
    Green et al. tuned mtry and the split rule with caret's default ranger grid (minimum node size
    fixed at 1) and did not publish the chosen values; the refit uses randomForest's default
    mtry = floor(sqrt(p)) (2 of EGrf's 7 features, 3 of EGrf-extended's 10) and a minimum leaf size of 1.
ABC (Fulco et al. 2019) is not refit: the feature tables carry its published score (column ABC).
    K562: the ABC score in ENCODE-rE2G's feature table. Astrocytes: ENCODE's DNase-only, averaged-Hi-C
    ABC for astrocytes (ENCFF440FMQ). The two are different variants of ABC.

A model is a learner, learn(X_train, y_train, X_test) -> one score per test pair (higher = more likely
regulatory), and its input columns in the screen's feature table.
"""
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from e2g.screens import read_table

INPUTS = Path(__file__).resolve().parent / "inputs"
RESULTS = INPUTS.parent / "results"          # train.py's predictions, export_scores.py's tables

RE2G_DNASE = ["numTSSEnhGene", "distanceToTSS", "normalizedDNase_prom", "sumNearbyEnhancers",
              "ubiquitousExpressedGene", "numCandidateEnhGene", "3DContactAvgHicTrack2",
              "ABCScoreDNaseOnlyAvgHicTrack2"]
RE2G_EXTENDED = [
    "numTSSEnhGene", "distanceToTSS", "activity_enh", "3DContact", "activity_enh_squared",
    "3DContact_squared", "activity_prom", "ABCNumerator", "ABCScore", "ABCDenominator",
    "numNearbyEnhancers", "sumNearbyEnhancers", "ubiquitousExpressedGene", "P2PromoterClass",
    "averageCorrWeighted", "H3K4me3_e_max_L_8", "H3K4me3_e_grad_max_L_8", "H3K27ac_e_grad_max_L_8",
    "DNase_e_grad_max_L_8", "H3K4me3_e_grad_min_L_8", "H3K27ac_e_grad_min_L_8", "DNase_e_grad_min_L_8",
    "H3K4me3_p_max_L_8", "H3K4me3_p_grad_max_L_8", "H3K27ac_p_grad_max_L_8", "DNase_p_grad_max_L_8",
    "H3K4me3_p_grad_min_L_8", "H3K27ac_p_grad_min_L_8", "DNase_p_grad_min_L_8", "EpiMapScore",
    "glsCoefficient", "PEToutsideNormalized", "PETcrossNormalized", "promCTCF", "enhCTCF",
    "HiCLoopOutsideNormalized", "HiCLoopCrossNormalized", "inTAD", "inCCD",
    "normalizedEP300_enhActivity", "normalizedDNase_enh", "normalizedDNase_prom",
    "normalizedH3K27ac_enh", "normalizedH3K27ac_prom"]
EGRF_NHA = ["Chip.H3K4me3", "Chip.H3K27ac", "Gene.Nearest", "Distance", "ATACseq.Pileup",
            "numTSSEnhGene", "Gene.StabilityIndex"]
EGRF_K562 = ["Chip.H3K4me3", "Chip.H3K27ac", "Gene.Nearest", "Distance", "numTSSEnhGene",
             "Gene.StabilityIndex", "DNAse.Pileup"]
EGRF_EXTENDED_K562 = EGRF_K562 + ["hic_contact", "normalizedEP300_enhActivity", "activity_prom"]


def logistic(X_train, y_train, X_test):
    """ENCODE-rE2G, with the settings of v1.0.0's config_training.yaml."""
    model = LogisticRegression(penalty=None, solver="lbfgs", tol=1e-4, max_iter=100_000_000, random_state=0)
    model.fit(np.log(np.abs(X_train) + 0.01), y_train)
    return model.predict_proba(np.log(np.abs(X_test) + 0.01))[:, 1]


def forest(X_train, y_train, X_test):
    """EGrf: mtry = floor(sqrt(number of features)) and a minimum leaf size of 1 (see above)."""
    model = RandomForestClassifier(n_estimators=1000, max_features=int(np.sqrt(X_train.shape[1])),
                                   min_samples_leaf=1, random_state=20260908, n_jobs=1)   # folds run in parallel
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]


#: screen stem -> model -> (learner, its input columns in comparators/inputs/<stem>.tsv.gz)
MODELS = {
    "k562": {
        "rE2G-DNase": (logistic, [f"rE2G-DNase:{f}" for f in RE2G_DNASE]),
        "rE2G-extended": (logistic, [f"rE2G-extended:{f}" for f in RE2G_EXTENDED]),
        "EGrf": (forest, [f"EGrf:{f}" for f in EGRF_K562]),
        "EGrf-extended": (forest, [f"EGrf:{f}" for f in EGRF_EXTENDED_K562]),
    },
    "nha": {
        "rE2G-DNase": (logistic, [f"rE2G-DNase:{f}" for f in RE2G_DNASE]),
        "EGrf": (forest, [f"EGrf:{f}" for f in EGRF_NHA]),
    },
}


def load_features(stem, pairs):
    """The screen's feature table, which must list the screen's pairs in the screen's order."""
    table = read_table(INPUTS / f"{stem}.tsv.gz")
    assert table["pair_id"].equals(pairs["pair_id"]), f"comparators/inputs/{stem}.tsv.gz: rows differ from the screen's"
    return table


def scorable(X):
    """Pairs a model can score: every input present. NaN marks a missing one (astrocyte rE2G-DNase: no ENCODE
    element at the enhancer); such a pair is not trained on and scores 0, below every real score."""
    return ~np.isnan(X).any(axis=1)
