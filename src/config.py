from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["Temperature", "DO", "pH", "Conductivity", "BOD", "Nitrate", "Fecal_Coliform", "Total_Coliform"]
PARTIAL_FEATURES = ["Temperature", "DO", "pH", "Conductivity"]
CLASSES = ["Excellent", "Good", "Poor", "Very Poor", "Unsuitable"]
SEED = 42
DATA_SEARCH_DIRS = [ROOT, ROOT / "data", ROOT / "datasets"]
MODEL_DIR = ROOT / "models"
ARTIFACT_DIR = ROOT / "artifacts"
