from pathlib import Path
import numpy as np
import pandas as pd
from .config import DATA_SEARCH_DIRS, FEATURES, CLASSES

REQUIRED = ["STATION CODE", "LOCATIONS", "STATE", "Year", *FEATURES, "WQI", "Water_Quality_Class"]

def locate_dataset(path: str | Path | None = None) -> Path:
    if path:
        p = Path(path)
        if p.is_file(): return p
        raise FileNotFoundError(f"Dataset not found: {p}")
    matches = []
    for folder in DATA_SEARCH_DIRS:
        if folder.exists(): matches.extend(p for p in folder.glob("*.csv") if p.is_file())
    if not matches: raise FileNotFoundError("No CSV found. Place the dataset in the project root, data/, or datasets/.")
    preferred = [p for p in matches if "dataset" in p.name.lower()]
    if len(preferred) == 1: return preferred[0]
    if len(matches) == 1: return matches[0]
    raise ValueError("Multiple CSV files found; pass an explicit dataset path: " + ", ".join(map(str, matches)))

def validate_frame(df: pd.DataFrame) -> dict:
    missing_cols = sorted(set(REQUIRED) - set(df.columns))
    if missing_cols: raise ValueError(f"Missing required columns: {', '.join(missing_cols)}")
    missing = df.isna().sum().to_dict()
    numeric = df[FEATURES + ["Year", "WQI"]].apply(pd.to_numeric, errors="coerce")
    invalid_numeric = {c: int(numeric[c].isna().sum()) for c in numeric if numeric[c].isna().any()}
    nonfinite = {c: int((~np.isfinite(numeric[c])).sum()) for c in numeric if not np.isfinite(numeric[c]).all()}
    negatives = {c: int((numeric[c] < 0).sum()) for c in ["Temperature", "DO", "pH", "Conductivity", "BOD", "Nitrate", "Fecal_Coliform", "Total_Coliform"]}
    impossible_ranges={"Temperature":int(((numeric.Temperature<0)|(numeric.Temperature>60)).sum()),"DO":int(((numeric.DO<0)|(numeric.DO>30)).sum()),"pH":int(((numeric.pH<0)|(numeric.pH>14)).sum())}
    extremes={}
    for c in FEATURES:
        q1,q3=numeric[c].quantile([.25,.75]);iqr=q3-q1
        extremes[c]=int(((numeric[c]<q1-3*iqr)|(numeric[c]>q3+3*iqr)).sum()) if iqr>0 else 0
    invalid_classes = sorted(set(df["Water_Quality_Class"].dropna().astype(str)) - set(CLASSES))
    return {"rows": len(df), "columns": len(df.columns), "missing": missing, "invalid_numeric": invalid_numeric,
            "nonfinite": nonfinite, "negative_measurements": {k:v for k,v in negatives.items() if v},"impossible_range_counts":impossible_ranges,
            "extreme_value_counts_iqr_3x":extremes,
            "invalid_classes": invalid_classes, "duplicate_rows": int(df.duplicated().sum()),
            "station_year_duplicates": int(df.duplicated(["STATION CODE", "Year"]).sum()),
            "literal_nan_state": int(df["STATE"].astype(str).str.upper().eq("NAN").sum()),
            "literal_nan_station_code": int(df["STATION CODE"].astype(str).str.upper().eq("NAN").sum())}

def load_dataset(path: str | Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(locate_dataset(path))
    report=validate_frame(df)
    errors=[]
    if any(report["missing"].values()): errors.append("missing values")
    if report["invalid_numeric"]: errors.append("non-numeric required values")
    if report["nonfinite"]: errors.append("infinite values")
    if report["negative_measurements"]: errors.append("negative physical measurements")
    if any(report["impossible_range_counts"].values()): errors.append("measurements outside broad physical bounds")
    if report["invalid_classes"]: errors.append("unsupported target classes")
    if errors: raise ValueError("Dataset validation failed: " + ", ".join(errors))
    return df

def dataset_summary(df: pd.DataFrame) -> dict:
    return {"rows": int(len(df)), "columns": list(df.columns), "year_min": int(df.Year.min()), "year_max": int(df.Year.max()),
            "class_counts": df.Water_Quality_Class.value_counts().reindex(CLASSES, fill_value=0).astype(int).to_dict(),
            "state_count_including_unknown": int(df.STATE.nunique()), "missing_by_column": df.isna().sum().astype(int).to_dict(),
            "validation": validate_frame(df)}
