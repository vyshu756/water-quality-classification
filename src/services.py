from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import yaml
from .config import FEATURES, CLASSES, MODEL_DIR, ARTIFACT_DIR
from .models import DeepMLP, AttNet
from .preprocessing import WaterPreprocessor
from .uncertainty import expected_calibration_error, prediction_set, uncertainty_summary
from .trust import assess_trust
from .ood import OODDetector

class DecisionService:
    def __init__(self, artifact_dir=ARTIFACT_DIR):
        self.artifact_dir=Path(artifact_dir); meta=json.loads((self.artifact_dir/"selected.json").read_text(encoding="utf-8"))
        self.name=meta["model"]; self.temperature=meta["temperature"]; self.conformal_q=meta["conformal_q"]
        self.preprocessor=pd.read_pickle(self.artifact_dir/"preprocessor.pkl")
        self.ood=pd.read_pickle(self.artifact_dir/"ood.pkl")
        self.ranges=pd.read_pickle(self.artifact_dir/"ranges.pkl")
        self.reference_raw=pd.read_pickle(self.artifact_dir/"reference_raw.pkl")
        stability_file=self.artifact_dir/"explanation_reliability.json"
        if stability_file.exists(): self.explanation_stability=json.loads(stability_file.read_text(encoding="utf-8")).get("stability",{}).get("project_defined_stability_score")
        else: self.explanation_stability=None
        cls=AttNet if self.name=="WQ-AttNet" else DeepMLP
        self.model=cls(); self.model.load_state_dict(torch.load(self.artifact_dir/(self.name+".pt"),map_location="cpu",weights_only=True)); self.model.eval()
    def probabilities(self, values):
        x=self.preprocessor.transform(values); 
        with torch.no_grad(): logits=self.model(torch.tensor(x)).numpy()/self.temperature
        z=np.exp(logits-logits.max(axis=1,keepdims=True)); return z/z.sum(axis=1,keepdims=True)
    def predict(self, values):
        probs=self.probabilities(values)[0]; idx=int(probs.argmax()); sets=prediction_set(probs[None,:],self.conformal_q)[0]
        x=self.preprocessor.transform(values); in_dist=self.ood.is_in_distribution(x[0]); bounds=[]
        raw=np.asarray(values,dtype=float).reshape(-1)
        for i,f in enumerate(FEATURES):
            lo,hi=self.ranges[f]
            if raw[i]<lo or raw[i]>hi: bounds.append(f"{f} is outside the observed range [{lo:.3g}, {hi:.3g}].")
        us=uncertainty_summary(probs,sets)
        trust=assess_trust(uncertainty_level=us["level"],prediction_set_width=len(sets),explanation_stability=self.explanation_stability,input_in_distribution=in_dist)
        return {"model":self.name,"predicted_class":CLASSES[idx],"probabilities":{c:float(probs[i]) for i,c in enumerate(CLASSES)},
          "prediction_set":[CLASSES[i] for i in sets],"uncertainty":us,"in_distribution":bool(in_dist),"trust":trust,
          "abstain_or_review":not trust["allowed"],"range_warnings":bounds,"near_boundary_alert":near_boundary(probs)}
    def explain(self, values):
        """Use SHAP when installed; clearly fall back to permutation sensitivity otherwise."""
        x=self.preprocessor.transform(values)
        try:
            import shap
            background=np.load(self.artifact_dir/"shap_background.npy")
            explainer=shap.KernelExplainer(lambda z:self.probabilities_from_scaled(z),background)
            vals=explainer.shap_values(x,nsamples=100)
            cls=int(self.probabilities(values)[0].argmax())
            if isinstance(vals,list): signed=np.asarray(vals[cls]).reshape(-1,len(FEATURES))[0]
            else:
                arr=np.asarray(vals)
                if arr.ndim==3 and arr.shape[1]==len(FEATURES): signed=arr[0,:,cls]
                elif arr.ndim==3 and arr.shape[-1]==len(FEATURES): signed=arr[cls,0,:]
                else: signed=arr.reshape(-1,len(FEATURES))[0]
            return {"method":"SHAP KernelExplainer","explained_class":CLASSES[cls],"local_shap_values":{f:float(v) for f,v in zip(FEATURES,signed)}}
        except Exception as exc:
            rng=np.random.default_rng(42); base=self.probabilities(values)[0]; impact={}
            for i,f in enumerate(FEATURES):
                altered=np.asarray(values,dtype=float).reshape(1,-1).copy(); altered[0,i]=self.ranges[f][0] if altered[0,i]>(self.ranges[f][0]+self.ranges[f][1])/2 else self.ranges[f][1]
                impact[f]=float(np.abs(self.probabilities(altered)[0]-base).sum())
            return {"method":"one-feature perturbation fallback (SHAP unavailable/failed)","importance":impact,"note":str(exc)[:250]}
    def probabilities_from_scaled(self,z):
        with torch.no_grad(): logits=self.model(torch.tensor(np.asarray(z,dtype=np.float32))).numpy()/self.temperature
        out=np.exp(logits-logits.max(axis=1,keepdims=True)); return out/out.sum(axis=1,keepdims=True)

def near_boundary(probabilities):
    probs=np.asarray(probabilities); idx=int(probs.argmax()); neighbors=[j for j in (idx-1,idx+1) if 0<=j<5]
    if not neighbors: return {"at_end_class":True,"risk":"low"}
    n=max(neighbors,key=lambda j:probs[j]); gap=float(probs[idx]-probs[n])
    return {"current_class":CLASSES[idx],"nearby_class":CLASSES[n],"probability_gap":gap,"risk":"high" if gap<.15 else "moderate" if gap<.3 else "low"}

def pollution_hypotheses(values):
    v=dict(zip(FEATURES,np.asarray(values,dtype=float).reshape(-1))); cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/"configs/pollution_rules.yaml").read_text(encoding="utf-8")); out=[]
    for r in cfg["rules"]:
        c=r["conditions"]
        ok=all(v[k[:-3]]>lim for k,lim in c.items() if k.endswith("_gt")) and all(v[k[:-3]]<lim for k,lim in c.items() if k.endswith("_lt"))
        if ok: out.append({k:r[k] for k in ["id","name","evidence","interpretation","limitation","actions"]})
    return out

def recommendations(prediction, hypotheses):
    cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/"configs/recommendation_rules.yaml").read_text(encoding="utf-8"))
    if not prediction["trust"]["allowed"]: return {"status":"verification_required","message":"Laboratory confirmation recommended.","reasons":prediction["trust"]["reasons"],"recommendations":[]}
    actions=list(cfg["class_actions"].get(prediction["predicted_class"],[]))
    for h in hypotheses: actions.extend(h["actions"])
    return {"status":"decision_support","disclaimer":cfg["disclaimer"],"recommendations":list(dict.fromkeys(actions))}
