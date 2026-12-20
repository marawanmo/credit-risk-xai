# Model Card: Credit-Risk RandomForest v1.0

**Intended use:** decision support for loan officers; human review required. Not for fully automated decisions.
**Data:** UCI Statlog German Credit, 1000 rows, 20 features. Target: 1 = bad risk.
**Model:** RandomForest in a Pipeline (n_estimators=400, max_depth=10, min_samples_leaf=3), threshold 0.25 (cost FN:FP = 5:1, an assumption).
**CV (dev, 5-fold):** ROC-AUC 0.798 ± 0.041.
**Test (single use):** ROC-AUC 0.801, recall 0.95, precision 0.38, balanced accuracy 0.643, confusion [[47,93],[3,57]].
**Baseline:** Logistic Regression, test ROC-AUC 0.81 (slightly higher; selection was frozen before test).
**Fairness (test):** age <25 vs >=25: DP diff 0.183, FPR 0.85 vs 0.63; sex: DP diff 0.077. Mitigation (age-specific threshold) cut age DP diff to 0.048 but reduced <25 recall (0.947 to 0.789). Small groups (39 and 61), so results are not conclusive. Metrics do not prove fairness.
**Limitations:** small dataset; old data (1994); low precision rejects many good applicants; explanations approximate model behaviour, not causality; counterfactual may not exist for strongly flagged cases.
**Monitoring:** weekly PSI per feature and prediction PSI (warn >=0.10, review >=0.25); monthly flagged-rate and FPR per age/sex group; retrain if PSI >=0.25 persists two months or recall/AUC drops >0.05 vs CV.
