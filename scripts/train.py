import argparse, json, random, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score
from scipy.special import softmax
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.config import FEATURES,CLASSES,SEED,ARTIFACT_DIR
from src.data import load_dataset,validate_frame
from src.preprocessing import WaterPreprocessor
from src.models import DeepMLP,AttNet
from src.evaluation import classification_metrics,bootstrap_metric_interval,paired_metric_difference_interval
from src.uncertainty import fit_temperature,conformal_quantile,expected_calibration_error,reliability_bins

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.use_deterministic_algorithms(True,warn_only=True)

def fit_model(model_cls,Xtr,ytr,Xv,yv,epochs=160,patience=20):
    model=model_cls(); weights=compute_class_weight(class_weight="balanced",classes=np.arange(5),y=ytr); criterion=torch.nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32))
    opt=torch.optim.Adam(model.parameters(),lr=.0005,weight_decay=.0005); scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode="max",factor=.5,patience=7)
    best=-1; best_state=None; waits=0
    xt=torch.tensor(Xtr,dtype=torch.float32); yt=torch.tensor(ytr,dtype=torch.long); xv=torch.tensor(Xv,dtype=torch.float32); yv_t=torch.tensor(yv,dtype=torch.long)
    rng=np.random.default_rng(SEED)
    for epoch in range(epochs):
        model.train(); order=rng.permutation(len(yt))
        for ix in np.array_split(order,max(1,int(np.ceil(len(order)/64)))):
            if len(ix)<2: continue
            opt.zero_grad(); loss=criterion(model(xt[ix]),yt[ix]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): pred=model(xv).argmax(1).numpy()
        score=f1_score(yv,pred,average="macro",zero_division=0); scheduler.step(score)
        if score>best+1e-5: best=score; best_state={k:v.detach().clone() for k,v in model.state_dict().items()}; waits=0
        else: waits+=1
        if waits>=patience: break
    model.load_state_dict(best_state); return model,epoch+1

def logits(model,x):
    model.eval()
    with torch.no_grad(): return model(torch.tensor(x,dtype=torch.float32)).numpy()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data",default=None); ap.add_argument("--epochs",type=int,default=160); ap.add_argument("--seed",type=int,default=SEED); args=ap.parse_args(); seed_everything(args.seed)
    df=load_dataset(args.data); report=validate_frame(df); print("Dataset:",json.dumps({"rows":len(df),"years":[int(df.Year.min()),int(df.Year.max())],"validation":report},default=str))
    X=df[FEATURES].to_numpy(dtype=float); y=pd.Categorical(df.Water_Quality_Class,categories=CLASSES,ordered=True).codes
    ix=np.arange(len(y)); train_ix,test_ix=train_test_split(ix,test_size=.20,random_state=args.seed,stratify=y)
    fit_ix,cal_ix=train_test_split(train_ix,test_size=.125,random_state=args.seed,stratify=y[train_ix])
    fit_ix,val_ix=train_test_split(fit_ix,test_size=.125,random_state=args.seed,stratify=y[fit_ix])
    prep=WaterPreprocessor().fit(X[fit_ix]); Xfit=prep.transform(X[fit_ix]); Xval=prep.transform(X[val_ix]); Xcal=prep.transform(X[cal_ix]); Xtst=prep.transform(X[test_ix])
    ARTIFACT_DIR.mkdir(parents=True,exist_ok=True); results={}; candidates=[]; test_predictions={}
    for name,cls in [("WQ-DeepMLP",DeepMLP),("WQ-AttNet",AttNet)]:
        model,n_epochs=fit_model(cls,Xfit,y[fit_ix],Xval,y[val_ix],args.epochs)
        val_probs=softmax(logits(model,Xval),axis=1);val_pred=val_probs.argmax(1); validation_macro_f1=float(f1_score(y[val_ix],val_pred,average="macro",zero_division=0))
        cal_logits=logits(model,Xcal); temp=fit_temperature(cal_logits,y[cal_ix]); cal_prob=softmax(cal_logits/temp,axis=1)
        q=conformal_quantile(cal_prob,y[cal_ix],.10); test_logits=logits(model,Xtst); probs=softmax(test_logits/temp,axis=1); pred=probs.argmax(1)
        metrics=classification_metrics(y[test_ix],pred,probs); metrics["macro_f1_ci_bootstrap"]=bootstrap_metric_interval(y[test_ix],pred,lambda a,b:f1_score(a,b,average="macro",zero_division=0)) if len(test_ix)>1 else [0,0]
        metrics["weighted_f1_ci_bootstrap"]=bootstrap_metric_interval(y[test_ix],pred,lambda a,b:f1_score(a,b,average="weighted",zero_division=0)) if len(test_ix)>1 else [0,0]
        metrics["expected_calibration_error"]=expected_calibration_error(probs,y[test_ix]); metrics["calibration_temperature"]=temp; metrics["conformal_quantile_alpha_0_10"]=q
        metrics["reliability_diagram_bins"]=reliability_bins(probs,y[test_ix])
        sets=1-probs<=q; metrics["conformal_empirical_coverage_test"]=float(np.mean(sets[np.arange(len(pred)),y[test_ix]])); metrics["mean_prediction_set_size_test"]=float(sets.sum(1).mean())
        metrics["epochs_trained"]=n_epochs;metrics["validation_macro_f1_for_preliminary_selection"]=validation_macro_f1;results[name]=metrics;candidates.append((validation_macro_f1,name,model,temp,q));test_predictions[name]=pred
        torch.save(model.state_dict(),ARTIFACT_DIR/(name+".pt")); print(name,json.dumps(metrics))
    _,best_name,best_model,temp,q=max(candidates,key=lambda z:z[0]);
    from sklearn.metrics import f1_score as _f1
    comparison={"weighted_f1_difference_attnet_minus_deepmlp":float(results["WQ-AttNet"]["weighted_f1"]-results["WQ-DeepMLP"]["weighted_f1"]),
      "paired_bootstrap_95pct_ci_weighted_f1_difference":paired_metric_difference_interval(y[test_ix],test_predictions["WQ-DeepMLP"],test_predictions["WQ-AttNet"],lambda a,b:_f1(a,b,average="weighted",zero_division=0)),
      "note":"Paired bootstrap uses identical held-out samples; this single split is exploratory, not a definitive superiority test."}
    pd.to_pickle(prep,ARTIFACT_DIR/"preprocessor.pkl");
    # Persist the training distribution for OOD checks and the constrained what-if search.
    pd.to_pickle(X[fit_ix],ARTIFACT_DIR/"reference_raw.pkl")
    from src.ood import OODDetector
    ood=OODDetector().fit(Xfit); pd.to_pickle(ood,ARTIFACT_DIR/"ood.pkl"); pd.to_pickle({f:(float(X[fit_ix,i].min()),float(X[fit_ix,i].max())) for i,f in enumerate(FEATURES)},ARTIFACT_DIR/"ranges.pkl")
    np.save(ARTIFACT_DIR/"shap_background.npy",Xfit[np.linspace(0,len(Xfit)-1,min(30,len(Xfit)),dtype=int)])
    meta={"version":1,"model":best_name,"temperature":temp,"conformal_q":q,"class_names":CLASSES,"features":FEATURES,"seed":args.seed,"training_rows":len(fit_ix),"test_rows":len(test_ix),"metrics":results}
    (ARTIFACT_DIR/"selected.json").write_text(json.dumps(meta,indent=2),encoding="utf-8"); (ARTIFACT_DIR/"metrics.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    (ARTIFACT_DIR/"paired_comparison.json").write_text(json.dumps(comparison,indent=2),encoding="utf-8")
    np.savez(ARTIFACT_DIR/"test_data.npz",X_raw=X[test_ix],y=y[test_ix])
    np.savez(ARTIFACT_DIR/"explanation_training_data.npz",X_fit_raw=X[fit_ix],y_fit=y[fit_ix],X_val_raw=X[val_ix],y_val=y[val_ix])
    print("Preliminary model:",best_name,"by early-stopping validation macro F1; run scripts/experiments.py to select by station-grouped CV before using downstream decision support. Artifacts:",ARTIFACT_DIR)

if __name__=="__main__": main()
