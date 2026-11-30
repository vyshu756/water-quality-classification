"""Offline explanation comparison, retraining stability, and negative-control experiment."""
import argparse,json,random,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch
from scipy.stats import spearmanr
from sklearn.metrics import f1_score
from src.config import FEATURES,CLASSES,ARTIFACT_DIR
from src.services import DecisionService
from src.models import DeepMLP,AttNet
from src.preprocessing import WaterPreprocessor
from src.evaluation import classification_metrics
from scripts.train import fit_model

def set_seed(seed): random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def pred(model,prep,raw):
    with torch.no_grad(): return torch.softmax(model(torch.tensor(prep.transform(raw),dtype=torch.float32)),dim=1).numpy()
def permutation_importance(model,prep,raw,y,seed=42,repeats=3):
    rng=np.random.default_rng(seed);base=pred(model,prep,raw).argmax(1);score=f1_score(y,base,average="macro",zero_division=0);out=[]
    for j,f in enumerate(prep.features):
        drops=[]
        for _ in range(repeats):
            x=np.array(raw,copy=True);x[:,j]=rng.permutation(x[:,j]);p=pred(model,prep,x).argmax(1);drops.append(score-f1_score(y,p,average="macro",zero_division=0))
        out.append(float(np.mean(drops)))
    return np.asarray(out),float(score)
def corr(a,b):
    c=spearmanr(a,b).statistic
    return float(c) if np.isfinite(c) else 0.
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--seeds",type=int,nargs="+",default=[42,43,44]);ap.add_argument("--epochs",type=int,default=60);ap.add_argument("--output",default=str(ARTIFACT_DIR/"explanation_reliability.json"));args=ap.parse_args()
    service=DecisionService(); selected=service.name; cls=AttNet if selected=="WQ-AttNet" else DeepMLP
    train=np.load(ARTIFACT_DIR/"explanation_training_data.npz");test=np.load(ARTIFACT_DIR/"test_data.npz");xf,yf,xv,yv=train["X_fit_raw"],train["y_fit"],train["X_val_raw"],train["y_val"];xt,yt=test["X_raw"],test["y"]
    prep=service.preprocessor; model=service.model
    perm,base=permutation_importance(model,prep,xt,yt)
    attention=None
    if isinstance(model,AttNet):
        with torch.no_grad(): attention=model.attention_weights(torch.tensor(prep.transform(xt),dtype=torch.float32)).numpy().mean(0)
    shap_importance=None;shap_note=None;shap_beeswarm=None;shap_plot_path=ARTIFACT_DIR/"plots"/"shap_global.png";local_shap_path=ARTIFACT_DIR/"plots"/"shap_local_waterfall.png";local_signed=None;local_base=None;local_class=None
    try:
        import shap
        background=np.load(ARTIFACT_DIR/"shap_background.npy"); n=min(20,len(xt)); explainer=shap.KernelExplainer(service.probabilities_from_scaled,background)
        values=explainer.shap_values(prep.transform(xt[:n]),nsamples=100,l1_reg="num_features(8)")
        if isinstance(values,list): arr=np.asarray(values)
        else: arr=np.asarray(values)
        if arr.ndim==3:
            if arr.shape[0]==n and arr.shape[1]==len(FEATURES):
                shap_importance=np.abs(arr).mean(axis=(0,2));shap_beeswarm=arr[:,:,int(np.argmax(pred(model,prep,xt[:n]).mean(axis=0)))];local_class=int(np.argmax(pred(model,prep,xt[:1])[0]));local_signed=arr[0,:,local_class]
            elif arr.shape[-1]==len(FEATURES): shap_importance=np.abs(arr).mean(axis=tuple(range(arr.ndim-1)))
        elif arr.ndim==2: shap_importance=np.abs(arr).mean(axis=0);local_signed=arr[0]
        ev=np.asarray(explainer.expected_value).reshape(-1);local_base=float(ev[local_class or 0]) if len(ev)>1 else float(ev[0])
        if shap_importance is None: shap_note=f"Unrecognized SHAP output shape: {arr.shape}"
    except Exception as e: shap_note=f"SHAP computation failed: {e}"
    if shap_importance is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({
            "font.family": "DejaVu Sans", "font.size": 15,
            "axes.labelcolor": "#0B2E34", "axes.labelsize": 17,
            "axes.titlecolor": "#0B2E34", "axes.titlesize": 18,
            "xtick.color": "#36545B", "ytick.color": "#36545B",
            "xtick.labelsize": 16, "ytick.labelsize": 16,
            "text.color": "#12343B",
        })
        shap_plot_path.parent.mkdir(parents=True,exist_ok=True)
        order=np.argsort(shap_importance)
        feature_labels=["Temperature","Dissolved Oxygen","pH","Conductivity","BOD","Nitrate","Fecal Coliform","Total Coliform"]
        fig,ax=plt.subplots(figsize=(11,7));ax.barh(np.asarray(feature_labels)[order],shap_importance[order],color="#168c83");ax.set_xlabel("Mean absolute SHAP value (model output scale)");ax.set_title("Global SHAP importance — selected model");ax.tick_params(axis="both",labelsize=16,colors="#36545B");ax.xaxis.label.set_color("#0B2E34");fig.tight_layout();fig.savefig(shap_plot_path,dpi=160);plt.close(fig)
        if shap_beeswarm is not None:
            try:
                shap.summary_plot(shap_beeswarm,prep.transform(xt[:n]),feature_names=feature_labels,show=False,max_display=8)
                plt.gcf().savefig(ARTIFACT_DIR/"plots"/"shap_beeswarm.png",dpi=160,bbox_inches="tight");plt.close(plt.gcf())
            except Exception as e: shap_note=(shap_note+"; " if shap_note else "")+f"Beeswarm plot unavailable: {e}"
        if local_signed is not None:
            try:
                import shap
                exp=shap.Explanation(values=np.asarray(local_signed),base_values=local_base,data=prep.transform(xt[:1])[0],feature_names=feature_labels)
                shap.plots.waterfall(exp,show=False,max_display=8);plt.gcf().savefig(local_shap_path,dpi=160,bbox_inches="tight");plt.close(plt.gcf())
            except Exception as e: shap_note=(shap_note+"; " if shap_note else "")+f"Waterfall plot unavailable: {e}"
    refit_importances=[]
    for seed in args.seeds:
        set_seed(seed); pp=WaterPreprocessor().fit(xf); a=pp.transform(xf); b=pp.transform(xv); t=pp.transform(xt)
        fitted,_=fit_model(cls,a,yf,b,yv,epochs=args.epochs,patience=12)
        # Permutation ranking on the same holdout makes run-to-run rankings comparable.
        scores,_=permutation_importance(fitted,pp,xt,yt,seed=seed,repeats=2);refit_importances.append(scores.tolist())
    top=3;overlaps=[];rank_corrs=[]
    for i in range(len(refit_importances)):
        for j in range(i+1,len(refit_importances)):
            a=np.asarray(refit_importances[i]);b=np.asarray(refit_importances[j]);ta=set(np.argsort(a)[-top:]);tb=set(np.argsort(b)[-top:]);overlaps.append(len(ta&tb)/top);rank_corrs.append(corr(a,b))
    stability=float(np.mean([.5*(o+(r+1)/2) for o,r in zip(overlaps,rank_corrs)])) if overlaps else None
    # Add an independent noise input to train a negative-control model, then check its permutation effect.
    rng=np.random.default_rng(706);nf=rng.uniform(0,1,size=(len(xf),1));nv=rng.uniform(0,1,size=(len(xv),1));nt=rng.uniform(0,1,size=(len(xt),1));noise_features=FEATURES+["Random_Noise"]
    xfa=np.column_stack([xf,nf]);xva=np.column_stack([xv,nv]);xta=np.column_stack([xt,nt]);pn=WaterPreprocessor(noise_features).fit(xfa);set_seed(706)
    noise_model,_=fit_model(lambda:cls(n_features=9),pn.transform(xfa),yf,pn.transform(xva),yv,epochs=args.epochs,patience=12)
    noise_perm,noise_base=permutation_importance(noise_model,pn,xta,yt,seed=707,repeats=5)
    report={"version":1,"selected_model":selected,"holdout_macro_f1":base,"feature_order":FEATURES,
      "permutation_importance_macro_f1_drop":dict(zip(FEATURES,perm.tolist())),
      "shap_global_plot":str(shap_plot_path.relative_to(ROOT)) if shap_importance is not None else None,
      "shap_local_waterfall":str(local_shap_path.relative_to(ROOT)) if local_signed is not None and local_base is not None else None,
      "attention_mean_weights":dict(zip(FEATURES,attention.tolist())) if attention is not None else "Not applicable: selected model is WQ-DeepMLP.",
      "shap_global_mean_abs":dict(zip(FEATURES,shap_importance.tolist())) if shap_importance is not None else None,"shap_note":shap_note,
      "spearman_shap_vs_permutation":corr(shap_importance,perm) if shap_importance is not None else None,
      "spearman_attention_vs_permutation":corr(attention,perm) if attention is not None else None,
      "wqi_formula_audit":{"included_parameters":["DO","pH","Conductivity","BOD","Nitrate","Fecal_Coliform","Total_Coliform"],"temperature_control":"Temperature excluded from the configured seven-parameter formula; report its model importance as a negative-control observation.","numerical_formula_contributions":"Unavailable because source ideal values, permissible limits, subindex transforms, unit weights, and generation provenance were not provided."},
      "temperature_negative_control_permutation_importance":float(perm[FEATURES.index("Temperature")]),
      "random_noise_negative_control":{"permutation_importance_macro_f1_drop":float(noise_perm[-1]),"base_macro_f1":noise_base,"trained_with_independent_random_feature":True},
      "stability":{"retraining_seeds":args.seeds,"top_k":top,"mean_top_k_overlap":float(np.mean(overlaps)) if overlaps else None,"mean_spearman_rank_correlation":float(np.mean(rank_corrs)) if rank_corrs else None,"project_defined_stability_score":stability,"interpretation":"Project-defined summary of top-3 overlap and rank agreement; not a universal standard."}}
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report,indent=2))
if __name__=="__main__":main()
