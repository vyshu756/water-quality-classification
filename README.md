# Water Quality Classification Using Machine Learning and Deep Learning

[![GitHub stars](https://img.shields.io/github/stars/vyshu756/water-quality-classification?style=for-the-badge)](https://github.com/vyshu756/water-quality-classification/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/vyshu756/water-quality-classification?style=for-the-badge)](https://github.com/vyshu756/water-quality-classification/network/members)
[![GitHub issues](https://img.shields.io/github/issues/vyshu756/water-quality-classification?style=for-the-badge)](https://github.com/vyshu756/water-quality-classification/issues)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

**Water Quality Classification** is an explainable machine-learning research and decision-support prototype. It combines two PyTorch classifiers with uncertainty estimation, out-of-distribution checks, model explanations, transparent rule-based environmental hypotheses, and an interactive Streamlit application backed by a FastAPI service.

> **Scope:** This project classifies historical, WQI-derived labels. It does not replace laboratory testing, regulatory assessment, or professional environmental judgment.

## 🖥️ Application Dashboard

<p align="center">
  <img src="frontend/screenshots/dashboard.png"
       alt="Water Quality Classification Dashboard"
       width="100%">
</p>

---
## 🚀 Live Demo

Experience the Water Quality Classification application:

<p align="center">
  <a href="YOUR_STREAMLIT_APP_URL">
    <img src="https://img.shields.io/badge/Live%20Demo-Launch%20Application-brightgreen?style=for-the-badge&logo=streamlit" alt="Live Demo">
  </a>
</p>

Explore the interactive application to analyze water samples, predict water quality categories, understand model explanations, and examine prediction reliability.

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Dataset Description](#dataset-description)
- [Water Quality Classification](#water-quality-classification)
- [Machine Learning and Deep Learning Methodology](#machine-learning-and-deep-learning-methodology)
- [Advanced ML Techniques](#advanced-ml-techniques)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [Model Evaluation and Results](#model-evaluation-and-results)
- [Screenshots and Demonstration](#screenshots-and-demonstration)
- [API Documentation](#api-documentation)
- [Testing](#testing)
- [Limitations and Responsible Use](#limitations-and-responsible-use)
- [Future Enhancements](#future-enhancements)
- [Potential Applications](#potential-applications)
- [Research and Technical Contributions](#research-and-technical-contributions)
- [Author and Acknowledgements](#author-and-acknowledgements)
- [License](#license)

## Project Overview

### What is water quality classification?

Water quality classification maps measured physical, chemical, and microbial indicators to a categorical status. In this repository, the five classes are derived from Water Quality Index (WQI) thresholds in [`configs/wqi.yaml`](configs/wqi.yaml). The classifier learns to reproduce those dataset labels from eight measurements.

### Why does it matter?

Water quality can vary across locations and over time. Laboratory analysis remains essential, but reviewing several indicators together can be time-consuming. A computational screening tool can help organize measurements, highlight patterns that merit follow-up, and make model behavior easier to inspect.

### What problem does this project address?

The project provides an end-to-end workflow for entering a water sample, predicting its WQI-derived class, examining model support and uncertainty, and reviewing evidence-linked follow-up suggestions. It packages offline model development, inference services, validation logic, and a user interface in one Python project.

### How is this different from a basic classifier?

The application does more than return a class label. It adds held-out calibration, conformal prediction sets, an input-distribution check, a configurable trust gate, local SHAP explanations with an explicitly labeled fallback, rule-based pollution hypotheses, and constrained model counterfactuals. It also compares full-input models with a separate four-sensor screening model and evaluates model selection using station-grouped cross-validation.

These additions improve transparency and provide review signals; they do **not** make the predictions causal, regulatory, or scientifically validated for deployment.

## Problem Statement

Conventional water assessment relies on collecting samples and conducting appropriate laboratory or field measurements. Those measurements require trained personnel, equipment, and quality-control procedures. An application can help interpret a set of recorded values consistently, but it cannot replace reliable sampling or accredited analysis.

This project addresses the narrower engineering problem of using historical measurements to classify water samples into the five WQI-derived categories represented in the supplied dataset. The labels are derived from WQI, not independent observations of pollution or health outcomes. The model may therefore learn patterns associated with the label-generation process rather than discover environmental truth.

The intended role is **preliminary screening and research decision support**: surface a likely class, show uncertainty and relevant limitations, and encourage confirmation when results are uncertain or outside the training distribution.

## Project Objectives

- Validate the input dataset and measurement values before training or inference.
- Train and compare two neural-network architectures on eight water indicators.
- Keep preprocessing fitted to training data to reduce data leakage.
- Evaluate classification, calibration, prediction-set coverage, and station-grouped performance.
- Provide understandable local explanations and clearly distinguish them from causal claims.
- Flag uncertain or out-of-distribution inputs and gate downstream advice.
- Offer a four-measurement screening path while communicating its reduced reliability.
- Deliver a usable Streamlit interface and a JSON FastAPI interface.
- Document dataset, modeling, and deployment limitations for responsible use.

## Key Features

### Interactive application

The Streamlit interface includes:

- **Home:** guided sample-analysis flow and a demonstration sample.
- **Analyze Water:** unit-labeled input fields for all eight model features, class support, reliability information, and range warnings.
- **AI Explanation:** local SHAP values where available; otherwise a labeled one-feature perturbation sensitivity view.
- **Pollution Insights:** configurable rule-based hypotheses with evidence and limitations, shown only when the trust checks allow downstream output.
- **What-If Simulator:** compares the current sample with changed measurements and displays class/support changes. It is a model scenario, not a treatment simulation.
- **Recommendations:** class- and rule-based investigation suggestions, gated by trust checks.
- **Quick Screening:** a separate model using Temperature, DO, pH, and Conductivity only.
- **Historical Samples:** selects an observation from the included CSV and runs it through the current model.
- **About the System:** explains the models, classes, data, metrics, reliability, and limitations.

The frontend invokes the Python decision service directly for model workflows. Authentication is handled through the local FastAPI service; the Streamlit app can start that service on its first authentication request.

### Prediction reliability and guardrails

Full predictions include calibrated class support, a conformal prediction set, an uncertainty summary, a Mahalanobis-based in-distribution flag, observed training-range warnings, a near-boundary alert, and trust-gate reasons. The trust gate can block pollution insights and recommendations when reliability checks are not satisfied.

### Authentication

The local authentication service stores password hashes using Argon2 and stores hashes of opaque bearer tokens in SQLite. Sessions expire after eight hours and can be revoked at logout. This is a local prototype implementation, not a production identity platform.

## System Architecture

### Architecture diagram

```mermaid
flowchart LR
    CSV["Historical dataset CSV"] --> VALIDATE["Schema and data validation"]
    VALIDATE --> PREP["Train-fitted preprocessing"]
    PREP --> TRAIN["Offline training and experiments"]
    TRAIN --> ART["Generated model and reliability artifacts"]

    USER["User"] --> UI["Streamlit frontend"]
    UI -->|Prediction, explanation, screening| SERVICE["Python decision services"]
    API["FastAPI REST API"] --> SERVICE
    SERVICE --> PREP2["Persisted preprocessing"]
    SERVICE --> MODEL["Selected PyTorch model"]
    SERVICE --> UNC["Calibration, conformal sets, OOD and trust checks"]
    SERVICE --> EXPLAIN["SHAP / sensitivity fallback"]
    SERVICE --> RULES["Configurable driver and recommendation rules"]
    ART --> PREP2
    ART --> MODEL
    ART --> UNC

    UI -->|Signup, signin, session check| API
    API --> AUTH["SQLite auth store + Argon2 password hashes"]
    SERVICE --> RESULT["Class, calibrated support, reliability and explanations"]
    RESULT --> UI
```

### Data and inference flow

1. **Load and validate:** `src.data` locates the CSV, checks required columns and validates numeric values, broad physical bounds, and supported labels.
2. **Prepare features:** `WaterPreprocessor` applies `log1p` to Nitrate and both coliform measurements, then applies a `StandardScaler` fitted on the model-fitting partition only.
3. **Train and evaluate offline:** `scripts/train.py` trains WQ-DeepMLP and WQ-AttNet and writes model, preprocessing, calibration, and reference-distribution files under `artifacts/`. `scripts/experiments.py` performs station-grouped evaluation, selects the app model by pooled weighted F1, and creates the four-feature model.
4. **Load artifacts:** the inference service loads the selected PyTorch weights, preprocessor, calibration values, OOD detector, observed ranges, and reference samples.
5. **Validate and predict:** submitted feature values are transformed in the saved feature order and passed to the selected model. Temperature-scaled scores are converted to class support.
6. **Assess reliability:** conformal prediction sets, uncertainty, observed-range warnings, OOD status, and explanation stability are combined by the trust gate.
7. **Generate outputs:** local explanations, qualitative pollution hypotheses, recommendations, and what-if comparisons are produced by their respective service functions.
8. **Present results:** Streamlit renders the user workflow; FastAPI exposes JSON endpoints and OpenAPI documentation.

### Training and runtime artifacts

The GitHub repository ignores `artifacts/` (except for a `.gitkeep` placeholder, if present). Model weights and the files needed for inference are generated locally; a clean clone must generate them before model-dependent pages or endpoints can work. Training is offline and is **not** triggered automatically when the app starts.

## Dataset Description

### Available dataset

The repository includes [`final ready dataset.csv`](final%20ready%20dataset.csv). It contains **1,577 records** from **2003–2014**, with **14 columns**. The project files do not document the original upstream dataset URL or full provenance; add a source citation if known before redistributing or publishing derived results.

The class distribution is imbalanced:

| WQI-derived class | Records |
|---|---:|
| Excellent | 104 |
| Good | 1,055 |
| Poor | 213 |
| Very Poor | 43 |
| Unsuitable | 162 |

The dataset includes station code, location, state, year, eight measurements, WQI, and the categorical target. The current model uses only the eight measured parameters; station, location, state, year, and WQI are excluded from model input features. The included CSV has no blank cells in the local checked copy, but metadata contains literal `NAN` markers in some records. The validator reports these markers and duplicate records.

### Model input parameters

| Feature | Meaning | Interface unit |
|---|---|---|
| Temperature | Water temperature at sampling point | °C |
| DO | Dissolved Oxygen | mg/L |
| pH | Acidity/alkalinity measurement | pH units |
| Conductivity | Electrical conductivity / dissolved-ion indicator | µS/cm |
| BOD | Biochemical Oxygen Demand | mg/L |
| Nitrate | Measured nitrate concentration | mg/L |
| Fecal Coliform | Microbial indicator measurement | MPN/100 mL |
| Total Coliform | Total coliform measurement | MPN/100 mL |

The model target is `Water_Quality_Class`, using the ordered labels Excellent, Good, Poor, Very Poor, and Unsuitable.

### Data quality and preprocessing

`src.data.validate_frame` checks required columns, missing and nonnumeric values, non-finite numeric entries, negative measurements, broad physical ranges for Temperature/DO/pH, unsupported classes, duplicate rows, station/year duplicates, and extreme values. Some checks are diagnostics; the loader rejects the main invalid input conditions but does not automatically deduplicate the dataset or remove statistical outliers.

Nitrate, Fecal Coliform, and Total Coliform are transformed with `log1p`. All model features are standardized using training-partition statistics. Temperature, DO, and pH receive broad range validation; the other nonnegative measurements are not assigned fixed maximum values by the API.

## Water Quality Classification

The configured mapping is implemented in [`configs/wqi.yaml`](configs/wqi.yaml) and [`src/wqi.py`](src/wqi.py):

| Category | Configured WQI interval |
|---|---:|
| Excellent | WQI < 50 |
| Good | 50 ≤ WQI < 100 |
| Poor | 100 ≤ WQI < 200 |
| Very Poor | 200 ≤ WQI < 300 |
| Unsuitable | WQI ≥ 300 |

These are the project's configured label boundaries. The source metadata needed to reconstruct the full seven-parameter WQI formula—including the precise ideal values, limits, sub-index transforms, unit weights, and label-generation provenance—is not included. The project therefore does not claim to reconstruct numerical WQI values or verify formula fidelity.

## Machine Learning and Deep Learning Methodology

### Input and output

The two principal models accept an 8-element vector in this fixed order:

`Temperature, DO, pH, Conductivity, BOD, Nitrate, Fecal_Coliform, Total_Coliform`

They produce five logits, one for each ordered WQI-derived class.

### WQ-DeepMLP

`DeepMLP` is a fully connected neural network:

```text
8 features
  -> Linear(128) -> ReLU -> BatchNorm -> Dropout(0.20)
  -> Linear(64)  -> ReLU -> BatchNorm -> Dropout(0.20)
  -> Linear(32)  -> ReLU -> Dropout(0.15)
  -> Linear(5 classes)
```

### WQ-AttNet

`AttNet` learns a feature-weighting vector from each input:

```text
8 features -> attention MLP -> 8 softmax weights
           -> element-wise weighted features
           -> 64 -> 32 -> 5-class backbone
```

The attention weights are model internals. They are not treated as stand-alone explanations or causal effects.

### Training methodology

The training script uses a stratified random split. For the recorded 1,577-row run, the split produced 965 fitting rows, 138 validation rows, 158 calibration rows, and 316 holdout-test rows. The model fitting partition alone estimates scaler statistics. Training uses class-weighted cross-entropy, Adam (learning rate `0.0005`, weight decay `0.0005`), mini-batches of up to 64, a learning-rate scheduler, early stopping on validation macro F1, and a fixed default seed of 42.

`scripts/experiments.py` additionally performs **three-fold StratifiedGroupKFold by station code**. It compares pooled grouped-fold results and selects the deployed model by weighted F1. Grouping by station helps reduce station leakage but does not demonstrate temporal or geographic transportability.

## Advanced ML Techniques

| Technique | What it is and how this project uses it | Practical role and caveat |
|---|---|---|
| **Feature scaling** | `StandardScaler` transforms the eight features; it is fitted only on the fitting partition and persisted for inference. | Keeps feature magnitudes manageable and ensures inference uses the same transformation as training. |
| **Log transformation** | `log1p` is applied to Nitrate, Fecal Coliform, and Total Coliform before scaling. | Compresses strongly skewed nonnegative values. The model still learns correlations, not environmental causality. |
| **SHAP explainability** | The service uses SHAP `KernelExplainer` with a saved scaled training background to estimate local contributions for the predicted class. | Shows how the model output changes with feature contributions. If SHAP is unavailable or errors, a clearly labeled one-feature perturbation sensitivity fallback is returned; the fallback has no contribution direction. Neither method proves cause. |
| **Temperature scaling** | A scalar temperature is fitted on a held-out calibration partition and applied to logits before softmax. | Adjusts score calibration. The resulting values are calibrated model support, not true probabilities of environmental state. |
| **Conformal prediction** | Split conformal uses calibration nonconformity `1 - p(true class)` at alpha 0.10; output sets contain classes whose `1 - p(class)` is at most the saved quantile. | Represents a set of plausible model labels and empirical coverage is reported. Validity depends on exchangeability; station/time shift can weaken it. |
| **Prediction uncertainty** | Entropy, top class support, and prediction-set width determine low/moderate/high uncertainty. | Makes ambiguous predictions visible and feeds the trust gate; it is not a comprehensive uncertainty guarantee. |
| **OOD detection** | A Mahalanobis distance is computed in standardized feature space. The 99th percentile of fitting-sample distances is the in-distribution cutoff. | Flags samples unlike the training distribution. It is a data-distance heuristic, not a guarantee of prediction reliability. |
| **Trust gate** | Blocks downstream decision support for high uncertainty, empty or overly wide prediction sets, missing/low explanation stability, or OOD input. | Encourages verification when defined checks fail. It does not independently validate the model or the measurement process. |
| **Counterfactual analysis** | Searches observed training-reference quantiles for one to three changed features, keeps Temperature fixed, and accepts only proposals predicted as the target class and marked in-distribution. API maximum is three changes (default two). | Illustrates model decision boundaries; it is not an intervention plan or a claim that changing a parameter will cause the predicted outcome. |
| **Quick Screening** | A separately trained four-input `DeepMLP` uses Temperature, DO, pH, and Conductivity. | Supports a preliminary limited-input workflow. Its held-out results are materially weaker than the full-input system; confirm with laboratory measurements. |

The offline explanation experiment also compares SHAP and permutation rankings where SHAP is available, examines explanation stability across retraining seeds, and trains a random-noise negative-control model. The project-defined stability score is an experiment-specific summary, not a universal metric.

## Technology Stack

| Area | Technologies used |
|---|---|
| Programming language | Python 3.10+ |
| Frontend | Streamlit, HTML/CSS embedded in Streamlit |
| Backend/API | FastAPI, Pydantic, Uvicorn |
| Machine learning | PyTorch, Scikit-learn |
| Data handling | NumPy, Pandas |
| Explainability | SHAP (with a labeled sensitivity fallback) |
| Visualization | Plotly, Matplotlib |
| Configuration | YAML / PyYAML |
| Local authentication | SQLite, Argon2 |
| Testing | pytest, HTTPX / FastAPI TestClient |
| Packaging | pip, setuptools, `pyproject.toml`, `requirements.txt` |

## Project Structure

```text
water-quality-classification/
├── README.md
├── .gitignore
├── final ready dataset.csv
├── pyproject.toml
├── requirements.txt
├── backend/
│   ├── __init__.py
│   ├── auth.py                  # Local SQLite/Argon2 authentication
│   └── main.py                  # FastAPI routes and request validation
├── configs/
│   ├── pollution_rules.yaml    # Configurable environmental hypotheses
│   ├── recommendation_rules.yaml
│   └── wqi.yaml                # WQI class boundaries and formula caveat
├── docs/
│   ├── api.md
│   ├── architecture.md
│   ├── limitations.md
│   └── research_methodology.md
├── frontend/
│   ├── streamlit_app.py        # Streamlit user interface and workflows
│   └── assets/
│       └── water-hero.png
├── scripts/
│   ├── evaluate.py             # Dataset audit, metrics and calibration plots
│   ├── experiments.py          # Grouped CV and four-sensor experiment
│   ├── explain.py              # Explainability/stability experiments
│   └── train.py                # Train models and save full-input artifacts
├── src/
│   ├── config.py               # Feature, class and path constants
│   ├── counterfactual.py       # Constrained model-scenario search
│   ├── data.py                 # Dataset discovery, loading and validation
│   ├── evaluation.py           # Classification and bootstrap metrics
│   ├── models.py               # DeepMLP and AttNet definitions
│   ├── ood.py                  # Mahalanobis distance detector
│   ├── partial.py              # Four-sensor inference service
│   ├── preprocessing.py        # log1p and persisted standardization
│   ├── services.py             # Prediction, explanations, rules and advice
│   ├── trust.py                # Downstream decision-support gate
│   ├── uncertainty.py          # Calibration and conformal prediction
│   └── wqi.py                  # WQI threshold mapping and audit
├── tests/
│   ├── test_auth.py
│   └── test_core.py
└── artifacts/                  # Generated locally; ignored by Git
    ├── *.pt, *.pkl, *.json
    └── plots/
```

The generated `artifacts/` directory is not supplied as tracked model output in the GitHub tree. Training and experiment commands create the files required by the app. Python cache files and virtual environments are also excluded by `.gitignore`.

## Installation and Setup

### Requirements

- Windows 10/11 with PowerShell
- Python 3.10 or later (the project metadata allows `>=3.10`)
- Git
- Internet access to install Python packages

PyTorch wheel availability can depend on Python version and CPU/GPU setup. This project runs inference on CPU by default; the code explicitly loads saved weights to CPU.

### 1. Clone the repository

```powershell
git clone https://github.com/vyshu756/water-quality-classification.git
cd water-quality-classification
```

### 2. Create and activate a virtual environment

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If Python 3.13 is not installed, substitute an installed Python 3.10+ launcher, for example `py -3.11`. If PowerShell blocks activation, use the Python executable inside `.venv` directly or follow your organization's PowerShell policy.

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` includes runtime and test dependencies. `pyproject.toml` also declares the package metadata and optional `dev` dependencies.

### 4. Generate model artifacts

Model weights, preprocessors, calibration values, OOD detectors, and reference samples are generated locally and ignored by Git. Run the scripts in this order:

```powershell
python scripts/train.py
python scripts/experiments.py
python scripts/explain.py
python scripts/evaluate.py
```

The dataset loader discovers the single CSV in the project root automatically. To train with a different dataset that satisfies the required schema:

```powershell
python scripts/train.py --data "C:\path\to\your\dataset.csv"
```

`scripts/experiments.py` expects the full-input training artifacts to exist. It performs station-grouped model comparison, updates the selected-model metadata, and creates four-sensor screening artifacts. `scripts/explain.py` also requires the training and test artifacts. These steps can take several minutes or longer, depending on hardware.

### Configuration and local state

The WQI boundaries, driver hypotheses, and recommendation rules are YAML files in `configs/`. Authentication creates a local SQLite database at `artifacts/auth.sqlite3`. Optional environment variables:

| Variable | Purpose | Default |
|---|---|---|
| `WQ_API_URL` | FastAPI base URL used by the Streamlit authentication client | `http://127.0.0.1:8000` |
| `WQ_AUTH_DB` | Override the local SQLite authentication database path | `artifacts/auth.sqlite3` |

PowerShell example:

```powershell
$env:WQ_API_URL = "http://127.0.0.1:8000"
$env:WQ_AUTH_DB = "C:\path\to\local-auth.sqlite3"
```

## Running the Application

### Start the Streamlit application

From the project root, with the virtual environment active and model artifacts generated:

```powershell
streamlit run frontend/streamlit_app.py
```

Open the **Local URL** shown in the terminal, usually `http://localhost:8501`. Create a local account from the entry screen, then use **Try a Sample Analysis** or enter measurements under **Analyze Water**. Authentication uses the local API; if it is not already running, the app starts it on the first authentication request.

### Start the API separately (optional)

Open another PowerShell terminal in the project root, activate the environment, and run:

```powershell
uvicorn backend.main:app --reload
```

The API is then available at `http://127.0.0.1:8000`; interactive OpenAPI documentation is at `http://127.0.0.1:8000/docs`.

### Understanding a prediction

The predicted class is the model's highest-support class, not a laboratory finding. The interface also shows calibrated class support, a conformal prediction set, uncertainty, OOD status, observed-range warnings, and near-boundary information. If trust checks fail, downstream pollution hypotheses or recommendations are withheld. Treat a narrow prediction set or a favorable class as model output—not proof of safe water.

## Model Evaluation and Results

The repository's `artifacts/` outputs are generated locally and are git-ignored. The following tables report the metric files present in the checked workspace; they are **not committed model artifacts** and may change with retraining, library versions, or data changes. Re-run the scripts to reproduce and regenerate the reports.

### Station-grouped cross-validation

Three-fold `StratifiedGroupKFold` groups by station code. The experiment selects the model with the highest pooled weighted F1:

| Model | Accuracy | Weighted F1 | Macro F1 | Quadratic weighted kappa |
|---|---:|---:|---:|---:|
| WQ-DeepMLP | 0.7888 | **0.8086** | 0.6849 | 0.8975 |
| WQ-AttNet | 0.7007 | 0.7420 | 0.6110 | 0.8610 |

The selected model in the recorded experiment is **WQ-DeepMLP**. Grouped folds help reduce repeated-station leakage but do not establish geographic or temporal generalization.

### Random holdout comparison and calibration

The following results come from the separate 20% random holdout split in `scripts/train.py`; this is not the station-grouped result above.

| Model | Accuracy | Weighted F1 | Macro F1 | ECE | Empirical conformal coverage |
|---|---:|---:|---:|---:|---:|
| WQ-DeepMLP | 0.7057 | 0.7376 | 0.5936 | 0.0531 | 0.9082 |
| WQ-AttNet | 0.7025 | 0.7394 | 0.6602 | 0.0686 | 0.9051 |

The nominal conformal target is 90% (alpha 0.10); the values shown are empirical coverage on this holdout and are not a guarantee for future samples. The test set contains 316 records.

### Four-sensor screening result

In the recorded separate screening experiment, the four-feature model (Temperature, DO, pH, Conductivity) achieved **0.4146 accuracy**, **0.4645 weighted F1**, and **0.3422 macro F1** on its test split. Its average prediction-set size was 2.49 and empirical coverage was 0.8639. This result is a concrete reason to treat Quick Screening as preliminary and not equivalent to the full eight-feature model.

### Confusion matrix

WQ-DeepMLP random holdout confusion matrix (316 records). Rows are true classes; columns are predicted classes, ordered Excellent, Good, Poor, Very Poor, Unsuitable:

| True \ Predicted | Excellent | Good | Poor | Very Poor | Unsuitable |
|---|---:|---:|---:|---:|---:|
| Excellent | 18 | 3 | 0 | 0 | 0 |
| Good | 42 | 143 | 26 | 0 | 0 |
| Poor | 1 | 4 | 35 | 3 | 0 |
| Very Poor | 0 | 0 | 4 | 3 | 2 |
| Unsuitable | 0 | 0 | 0 | 8 | 24 |

Results show substantial class imbalance and weaker performance for some minority classes. In this holdout, WQ-DeepMLP's per-class F1 was 0.44 for Excellent and 0.26 for Very Poor. Weighted metrics are influenced by the dominant Good class; consider macro F1 and per-class metrics when reviewing model quality.

## Screenshots and Demonstration

The repository currently contains the water-themed asset [`frontend/assets/water-hero.png`](frontend/assets/water-hero.png), but does not contain screenshots of the running application or dashboard. Add captures to `docs/screenshots/` and use the relative paths below when those images are available:

| Screenshot | Suggested filename |
|---|---|
| Application homepage | `docs/screenshots/homepage.png` |
| Measurement input form | `docs/screenshots/input-form.png` |
| Prediction and reliability result | `docs/screenshots/prediction-result.png` |
| Local explainability view | `docs/screenshots/explanation.png` |
| Model evaluation / calibration | `docs/screenshots/model-evaluation.png` |
| Dashboard and historical visualization | `docs/screenshots/dashboard.png` |

Markdown placeholder example (uncomment after adding the capture):

```markdown
![Application homepage](docs/screenshots/homepage.png)
```

## API Documentation

All measurements are JSON objects. Full-model routes require the eight exact feature keys:

```json
{
  "Temperature": 27.0,
  "DO": 5.5,
  "pH": 7.2,
  "Conductivity": 800.0,
  "BOD": 8.0,
  "Nitrate": 6.0,
  "Fecal_Coliform": 1800.0,
  "Total_Coliform": 8000.0
}
```

Temperature must be between 0 and 60, DO between 0 and 30, and pH between 0 and 14; all values must be finite and nonnegative. Values outside observed training ranges can still be accepted, but return range warnings and may be flagged OOD.

### Main endpoints

| Method and path | Purpose | Request / response notes |
|---|---|---|
| `GET /health` | Basic service/artifact-presence check | Returns status and whether `artifacts/selected.json` exists; it is not a deep model-readiness check. |
| `GET /model-info` | Selected model, features, class list, artifact version | Loads the inference service; requires valid model artifacts. |
| `GET /metrics` | Reads generated `artifacts/metrics.json` | Returns holdout metrics for both models; unavailable until training. |
| `GET /dataset-summary` | Validates and summarizes the dataset | Includes rows, year bounds, class counts, missing values, and validation details. |
| `POST /validate-input` | Validates measurements and evaluates OOD/range status | Full eight-feature body; returns `valid`, `in_distribution`, and `range_warnings`. |
| `POST /predict` | Full-model prediction | Returns class, support by class, prediction set, uncertainty, trust, range warnings, and boundary alert. |
| `POST /what-if` | Marks a full prediction as a simulation | Returns `simulation: true` plus the prediction output. |
| `POST /partial-predict` | Four-sensor screening prediction | Body contains Temperature, DO, pH, Conductivity; screening artifacts are required. |
| `POST /explain` | Local explanation for the full model | Returns SHAP contributions or a labeled perturbation-sensitivity fallback. |
| `POST /pollution-drivers` | Configured environmental hypotheses | Returns model evidence and rule inferences; hypotheses are blocked if trust checks fail. |
| `POST /recommendation` | Rule- and class-based follow-up suggestions | Recommendations are withheld when the trust gate fails. |
| `POST /counterfactual` | Search for a constrained model scenario | Full measurement body plus optional `target_class` and `max_changes` (1–3, default 2). Temperature is held fixed. |

Example request using PowerShell:

```powershell
$measurement = @{
  Temperature = 27.0; DO = 5.5; pH = 7.2; Conductivity = 800.0
  BOD = 8.0; Nitrate = 6.0; Fecal_Coliform = 1800.0; Total_Coliform = 8000.0
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" `
  -Method Post -ContentType "application/json" -Body $measurement
```

### Authentication endpoints

| Method and path | Purpose |
|---|---|
| `POST /auth/signup` | Create an account with `email_or_phone`, `password`, and `confirm_password`. Passwords must be at least 12 characters. |
| `POST /auth/signin` | Sign in; returns an opaque bearer token with an eight-hour expiry. |
| `GET /auth/me` | Return the authenticated user; requires an Authorization header containing the access token returned by signin. |
| `POST /auth/logout` | Revoke the authenticated session; requires a bearer token. |

The current API applies authentication to `/auth/me` and `/auth/logout`; prediction endpoints are not protected by an authentication dependency. Do not expose this prototype publicly without adding appropriate access controls, transport security, abuse protection, and deployment hardening.

For schemas and interactive request/response examples, start the API and visit `http://127.0.0.1:8000/docs`. Additional notes are in [`docs/api.md`](docs/api.md).

## Testing

The project uses `pytest`. Tests cover dataset schema and validation, preprocessing, neural-network outputs and attention weights, uncertainty and trust behavior, rule-based insights, WQI thresholds, OOD checks, counterfactual constraints, API validation, authentication, and inference/explanation responses when artifacts are available.

Run the suite from the repository root:

```powershell
pytest -q
```

The artifact-dependent inference test is skipped when training artifacts are absent. Generate artifacts using the setup commands before expecting all model-dependent paths to be exercised.

## Limitations and Responsible Use

- **WQI-derived labels:** the classes are derived from WQI and are not independent pollution ground truth.
- **Incomplete formula provenance:** source constants and provenance needed to reconstruct the WQI formula are unavailable.
- **Small, imbalanced, historical dataset:** 1,577 records from 2003–2014; Good dominates, while Very Poor has only 43 records.
- **Limited coverage:** the dataset may not represent all regions, water bodies, seasons, or current conditions. The upstream dataset source is not identified in the repository.
- **Generalization:** station-grouped folds reduce one form of leakage but do not prove temporal or geographic transportability.
- **Calibration assumptions:** calibration and conformal coverage can degrade under distribution shift; probabilities are model support, not environmental truth.
- **Heuristic OOD detection:** Mahalanobis distance is a training-distribution check, not a correctness guarantee.
- **Explanations are not causes:** SHAP, perturbation sensitivity, and attention do not establish causal drivers.
- **Rule-based pollution insights:** configured thresholds create qualitative hypotheses; they do not identify a source or pathogen.
- **Counterfactuals are not interventions:** suggested model-boundary changes do not predict the outcome of real remediation.
- **Quick Screening is weaker:** the four-feature model has materially lower recorded test performance and must be treated as preliminary.
- **No real-time monitoring:** historical replay is not a live sensor or IoT data pipeline.
- **Authentication is local-prototype grade:** no password reset delivery, MFA, rate limiting, or production secret management is configured.

**Use accredited laboratory testing and qualified environmental professionals for consequential decisions.** This software is a research and decision-support prototype, not a substitute for water testing or regulatory certification.

## Future Enhancements

The following are proposed directions, not current project features:

- Integrate validated live sensor streams and build a real-time monitoring pipeline.
- Expand the dataset across more regions, years, seasons, and independently verified labels.
- Add temporal and geographic external validation, data-drift monitoring, and model version tracking.
- Improve the four-sensor model or keep it strictly as a low-confidence triage path.
- Add model benchmarking against appropriate non-neural baselines and richer uncertainty evaluation.
- Add a secure deployment profile with HTTPS, rate limiting, robust identity management, and managed secrets.
- Package the inference service for containerized or cloud deployment.
- Build mobile-friendly workflows or a dedicated mobile client.
- Add data lineage, dataset license/source attribution, and a documented model card.
- Publish reproducible, versioned training and evaluation artifacts where licensing and storage permit.

## Potential Applications

Subject to independent validation and appropriate laboratory confirmation, the workflow could support:

- **Environmental monitoring:** organizing historical samples and highlighting locations that merit follow-up.
- **Water treatment facilities:** summarizing sample trends for internal investigation; not setting treatment parameters.
- **Industrial water management:** preliminary review of operational measurements and identification of possible anomalies.
- **Research institutions:** exploring WQI-derived classification, interpretability, calibration, and grouped validation methods.
- **Preliminary screening:** triaging samples for confirmatory measurement, with the four-sensor mode treated as especially limited.

These are potential uses, not validated deployments or claims of regulatory suitability.

## Research and Technical Contributions

This repository brings together:

1. An end-to-end data-validation, train, evaluate, explain, and infer workflow.
2. A comparison between a multilayer perceptron and a learned feature-weighting neural network.
3. Training-only preprocessing with persisted transforms and distinct validation, calibration, and test portions.
4. Station-grouped cross-validation for model selection, alongside a separately reported random holdout.
5. Temperature scaling, split-conformal prediction sets, and empirical reliability metrics.
6. A distance-based OOD signal and explicit trust-gated downstream outputs.
7. SHAP/permutation explanation experiments, retraining stability analysis, and negative controls.
8. Configurable, evidence-linked environmental hypotheses and rule-based follow-up suggestions.
9. A constrained counterfactual search and a separately evaluated four-sensor screening experiment.
10. A Streamlit application, FastAPI interface, and local password-hashed account flow.

The project's technical value lies in integrating these components while explicitly documenting what they cannot establish. It is an applied research prototype, not evidence that the underlying class labels are scientifically complete or that the system is ready for operational decisions.

## Author and Acknowledgements

**Author:** Gujjari Vyshnavi  
**GitHub:** [@vyshu756](https://github.com/vyshu756)  
**Project repository:** [water-quality-classification](https://github.com/vyshu756/water-quality-classification)

No separate email or contact address is listed in this repository. For project questions, use the repository's GitHub issues or the author's public GitHub profile.

The project uses open-source Python libraries listed in [`requirements.txt`](requirements.txt) and [`pyproject.toml`](pyproject.toml). The source of the included dataset is not documented in the repository; dataset attribution and redistribution terms should be confirmed and added when known.

## License

No `LICENSE` file is present in the repository. Therefore, this project does **not** currently declare an open-source license. Add an appropriate license file before granting reuse, modification, or redistribution permissions. The absence of a license should not be interpreted as permission to reuse the code or dataset.
