# API

Start with `uvicorn backend.main:app --reload`. Interactive OpenAPI docs are at `/docs`.

- `GET /health`, `/model-info`, `/metrics`, `/dataset-summary`
- `POST /validate-input`, `/predict`, `/what-if`, `/explain`
- `POST /partial-predict` accepts Temperature, DO, pH, and Conductivity for the separate screening model.
- `POST /counterfactual`, `/pollution-drivers`, `/recommendation`

Prediction bodies use all eight numeric feature names as JSON keys. Values are range checked for basic physical impossibilities; observed training-range warnings and Mahalanobis OOD status are included in output.
