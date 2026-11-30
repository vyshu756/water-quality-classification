import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.data import load_dataset,dataset_summary
from src.config import ARTIFACT_DIR
from src.wqi import audit

def main():
    df=load_dataset(); report={"dataset":dataset_summary(df),"wqi_threshold_audit":audit(df)}
    p=ARTIFACT_DIR/"metrics.json"
    if p.exists():
        report["model_metrics"]=json.loads(p.read_text(encoding="utf-8"))
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plot_dir=ARTIFACT_DIR/"plots";plot_dir.mkdir(parents=True,exist_ok=True)
        for name,metrics in report["model_metrics"].items():
            bins=metrics.get("reliability_diagram_bins",[]);fig,ax=plt.subplots(figsize=(5.5,5))
            ax.plot([0,1],[0,1],"--",color="#777",label="perfect calibration")
            if bins: ax.plot([b["confidence"] for b in bins],[b["accuracy"] for b in bins],"o-",color="#168c83",label=name)
            ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean predicted confidence",ylabel="Observed accuracy",title=f"Holdout reliability — {name}");ax.legend();fig.tight_layout();fig.savefig(plot_dir/f"calibration_{name.replace('-','_')}.png",dpi=150);plt.close(fig)
    else: report["model_metrics"]="Unavailable; run python scripts/train.py"
    print(json.dumps(report,indent=2,default=str))
if __name__=="__main__": main()
