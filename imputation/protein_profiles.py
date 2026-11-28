"""Assay backgrounds, pilot contrasts, and configurations for the regular benchmark."""
CONTEXTS = {
    "mthfr": {f"{bg}{dose}": f"mthfr_{bg}" for bg in ("av", "wt") for dose in (12, 25, 100, 200)},
    "agxt": {f"{bg}_{dose}_b6": f"agxt_{bg}"
             for bg in ("reference", "minor") for dose in ("low", "supplemented")},
    "cbs": {"low_b6": "cbs", "high_b6": "cbs"},
    "aire": {"reporter": "aire"},
}
PILOT_SOURCE = {("agxt", "reference_supplemented_b6"): "reference_low_b6", ("cbs", "high_b6"): "low_b6"}
WITHIN = ("mean", "knn_direct", "knn_diff", "pca")
SELF_OR_BETWEEN = ("single", "rf")
BETWEEN = ("dual", "pmm", "regression")
REGRESSIONS = ("basic_linear", "oneparam_linear", "full_interaction_linear",
               "full_interaction_mixed", "mixed_random")
PCA_RANKS = (1, 2, 4, 10, 20, 22)
RATES = (10, 20, 40, 60, 80, 90)
