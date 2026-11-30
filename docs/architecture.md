# Architecture

The project separates CSV validation, train-fitted preprocessing, PyTorch model definitions, inference services, uncertainty/trust logic, recommendation rules, FastAPI, and Streamlit. Model training is offline (`scripts/train.py`); the application reads versioned files under `artifacts/` and does not retrain during startup.

The training split is stratified and separated into fit, early-stopping validation, calibration/conformal calibration, and holdout test portions. Only the fit portion estimates log transforms' scaler parameters. The target has five ordered classes. Holdout metrics compare models but do not select the deployed artifact; the experiment script selects using pooled weighted F1 from stratified station-grouped cross-validation. This remains a prototype evaluation, and preregistered nested grouped validation is needed before scientific superiority claims.

`backend/main.py` exposes JSON endpoints. `frontend/streamlit_app.py` calls the same Python service directly. Files in `artifacts/` and `models/` are generated and ignored by git.
