
# Water Quality AI

**Explainable AI-Based Water Quality Assessment and Decision Support System**

## See the application

Start the Streamlit interface:

```powershell
streamlit run frontend/streamlit_app.py
```

Open the **Local URL** printed in the terminal (usually `http://localhost:8501`). Select **Try a Sample Analysis** on Home, or go to **Analyze Water** and enter the eight measured values. The navigation then takes you through the AI result, explanation, probable pollution drivers, recommendations, and What-If Simulator. **Quick Screening** runs the four-input model. **Historical Samples** lets you replay an existing observation.

The first user can create an account from **Sign Up**. If the local FastAPI service is not already running, the Streamlit app starts the existing service on the first authentication request. Accounts are stored in the local SQLite database at `artifacts/auth.sqlite3`; passwords are stored as Argon2 hashes. The Streamlit session holds a short-lived opaque token, and logout revokes it. The database path can be overridden with `WQ_AUTH_DB`, and the FastAPI URL with `WQ_API_URL` (default `http://127.0.0.1:8000`). Password reset is not configured because the project has no email/phone delivery service.

If model or screening artifacts are missing, train them once:

```powershell
python scripts/train.py
python scripts/experiments.py
python scripts/explain.py
```

The Streamlit app does not train models on startup. Its HTML page is the product interface; technical performance details are tucked under **About the System**.

## Install from a clean environment

Python 3.10 or later is required. Python 3.13 is supported by the current dependency set.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/train.py
python scripts/experiments.py
python scripts/explain.py
python scripts/evaluate.py
pytest -q
```

After installation, run Streamlit:

```powershell
streamlit run frontend/streamlit_app.py
```

For standalone API use, start FastAPI separately with `uvicorn backend.main:app --reload`. Its OpenAPI documentation is at `http://127.0.0.1:8000/docs`.

## User journey

- **Analyze Water:** grouped, unit-labeled inputs and an immediate five-class result.
- **AI Explanation:** local SHAP contributions, with model-support direction where available.
- **Pollution Insights:** probable, rule-based hypotheses tied to observed values and reference percentiles.
- **Recommendations:** evidence-gated actions for investigation and confirmation.
- **What-If Simulator:** before/after class and calibrated support comparison when inputs change.
- **Quick Screening:** separate model using Temperature, DO, pH, and Conductivity.
- **Historical Samples:** select a dated sample, inspect its measurements, and run it through the model.
- **About the System:** expandable model, data, reliability, performance, and limitation details.

## Data and model

The CSV is discovered in the repository root, `data/`, or `datasets/`. For a specific file, pass it to training: `python scripts/train.py --data path\to\dataset.csv`. The model uses Temperature, DO, pH, Conductivity, BOD, Nitrate, Fecal Coliform, and Total Coliform. Nitrate and coliform counts use `log1p`; scaling is fit on the training portion only.

WQ-DeepMLP and WQ-AttNet are trained offline. Holdout metrics compare the models; station-grouped cross-validation selects the application model. SHAP, calibration, conformal prediction sets, explanation reliability, out-of-distribution checks, driver rules, and recommendations use the saved artifacts and existing services.

## Responsible use

The five classes are derived from WQI and are not independent observed pollution ground truth. The dataset does not contain all source-formula values needed to reconstruct numerical WQI contributions. Pollution drivers are qualitative hypotheses, and what-if scenarios describe model behavior; neither establishes causality. Recommendations are decision-support suggestions, not engineering plans. Historical data covers 2003–2014 and may not represent current conditions. Quick Screening is preliminary. The system does not replace laboratory testing, regulatory assessment, or professional environmental judgment.

For technical detail, see [docs/architecture.md](docs/architecture.md), [docs/research_methodology.md](docs/research_methodology.md), [docs/api.md](docs/api.md), and [docs/limitations.md](docs/limitations.md).
