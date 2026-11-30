from pathlib import Path
import yaml

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "wqi.yaml"
def load_rules():
    with CONFIG.open(encoding="utf-8") as f: return yaml.safe_load(f)
def classify_wqi(value):
    for rule in load_rules()["thresholds"]:
        if value < rule["upper"]: return rule["class"]
    return "Unsuitable"
def audit(df):
    predicted = df.WQI.map(classify_wqi)
    return {"matches": int((predicted == df.Water_Quality_Class).sum()), "rows": len(df),
            "agreement": float((predicted == df.Water_Quality_Class).mean()),
            "mismatches": df.loc[predicted != df.Water_Quality_Class, ["WQI","Water_Quality_Class"]].assign(recomputed=predicted[predicted != df.Water_Quality_Class]).head(20).to_dict("records")}
