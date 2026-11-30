# Research methodology

## Target and inputs

The five classes are WQI-derived categories (Excellent, Good, Poor, Very Poor, Unsuitable), not independently observed pollution labels. Predictors are Temperature, DO, pH, Conductivity, BOD, Nitrate, Fecal_Coliform, and Total_Coliform. Station, state, and year are excluded from model features.

## Preprocessing and models

Nitrate and both coliform counts receive `log1p`; a StandardScaler is fitted only on the model fitting partition. WQ-DeepMLP and WQ-AttNet are PyTorch implementations with Adam, class weighting, weight decay, dropout, early stopping, and a fixed random seed. The attention scores are inspected alongside other importance methods and are not treated as explanations by themselves.

## Uncertainty

Temperature scaling is fitted on a held-out calibration subset. ECE is reported on the holdout. A split conformal prediction set uses calibration nonconformity `1 - p(true class)` at alpha 0.10. Its finite-sample validity assumes exchangeability; repeated stations and distribution shift weaken that assumption. Output probabilities are calibrated scores, not true probabilities of environmental state.

## Label audit and explanations

Threshold audit uses the configured class breaks. Dataset-level class matching is reported dynamically. The source material needed to reconstruct exact seven-parameter WQI subindices, ideal values, permissible limits, and unit weights is absent, so the prototype does not claim numerical formula fidelity. `scripts/explain.py` measures Temperature permutation importance, trains an independent random-noise negative-control model, compares SHAP/permutation/attention rankings, and estimates explanation rank stability across retraining seeds. `scripts/experiments.py` runs StratifiedGroupKFold by station and compares full and four-sensor models. Run both scripts after training to create their artifacts.

SHAP KernelExplainer is used if the optional dependency is available; otherwise the API reports a one-feature perturbation fallback and labels it clearly. Neither SHAP nor attention establishes causality.
