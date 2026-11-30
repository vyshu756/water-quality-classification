import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .config import ARTIFACT_DIR,CLASSES,PARTIAL_FEATURES
from .models import DeepMLP
from .uncertainty import prediction_set,uncertainty_summary
from .trust import assess_trust

class PartialSensorService:
    def __init__(self,artifact_dir=ARTIFACT_DIR):
        p=Path(artifact_dir); meta=json.loads((p/"partial_sensor.json").read_text(encoding="utf-8"));self.temperature=meta["temperature"];self.q=meta["conformal_q"]
        self.preprocessor=pd.read_pickle(p/"partial_preprocessor.pkl");self.ood=pd.read_pickle(p/"partial_ood.pkl");self.ranges=pd.read_pickle(p/"partial_ranges.pkl")
        self.reference_raw=np.load(p/"partial_reference.npz")["X_raw"];self.model=DeepMLP(n_features=len(PARTIAL_FEATURES));self.model.load_state_dict(torch.load(p/"partial_sensor.pt",map_location="cpu",weights_only=True));self.model.eval()
    def predict(self,values):
        x=self.preprocessor.transform(values)
        with torch.no_grad(): logits=self.model(torch.tensor(x,dtype=torch.float32)).numpy()/self.temperature
        p=np.exp(logits-logits.max(axis=1,keepdims=True));p=p/p.sum(axis=1,keepdims=True);p=p[0];sets=prediction_set(p[None,:],self.q)[0];unc=uncertainty_summary(p,sets)
        d=self.ood.score(x[0]);inside=d<=self.ood.threshold_;trust=assess_trust(uncertainty_level=unc["level"],prediction_set_width=len(sets),explanation_stability=None,input_in_distribution=inside)
        return {"mode":"four-sensor screening","predicted_class":CLASSES[int(p.argmax())],"probabilities":{c:float(p[i]) for i,c in enumerate(CLASSES)},"prediction_set":[CLASSES[i] for i in sets],"uncertainty":unc,"ood_distance":float(d),"in_distribution":bool(inside),"trust":trust,"limitations":"Screening experiment only; lab measurements and confirmation are necessary for decisions."}
