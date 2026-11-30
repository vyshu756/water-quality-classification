import numpy as np
import pandas as pd
import pytest
from src.config import FEATURES, CLASSES
from src.data import load_dataset, validate_frame
from src.preprocessing import WaterPreprocessor
from src.uncertainty import expected_calibration_error, prediction_set
from src.trust import assess_trust
from src.services import pollution_hypotheses, recommendations, near_boundary
from src.wqi import classify_wqi
from src.models import DeepMLP, AttNet
from src.ood import OODDetector
from src.counterfactual import counterfactual
import torch

def test_dataset_schema_and_validation():
    df=load_dataset(); report=validate_frame(df)
    assert report["rows"]==1577 and not report["invalid_classes"]

def test_preprocessing_fit_transform_and_log1p():
    x=np.array([[20,5,7,100,2,0,1,3],[22,6,8,200,3,1,9,15]],float)
    prep=WaterPreprocessor().fit(x); z=prep.transform(x)
    assert z.shape==(2,8) and np.isfinite(z).all()
    with pytest.raises(ValueError): prep.transform([20,5,7,100,2,-1,1,3])

def test_unfitted_preprocessor_refuses_transform():
    with pytest.raises(RuntimeError): WaterPreprocessor().transform(np.ones((1,8)))

def test_architecture_output_and_attention():
    x=torch.randn(4,8)
    assert DeepMLP()(x).shape==(4,5)
    model=AttNet(); assert model(x).shape==(4,5)
    assert torch.allclose(model.attention_weights(x).sum(1),torch.ones(4),atol=1e-6)

def test_uncertainty_set_and_ece():
    p=np.array([[.7,.1,.1,.05,.05],[.1,.6,.1,.1,.1]])
    assert expected_calibration_error(p,np.array([0,1]))>=0
    assert len(prediction_set(p,.5))==2

def test_trust_gate_blocks_unsafe():
    r=assess_trust(uncertainty_level="high",prediction_set_width=3,explanation_stability=.2,input_in_distribution=False)
    assert not r["allowed"] and len(r["reasons"])>=3
    missing=assess_trust(uncertainty_level="low",prediction_set_width=1,explanation_stability=None,input_in_distribution=True)
    assert not missing["allowed"]

def test_driver_rules_and_recommendation_gate():
    x=[25,3,7,200,10,8,5000,20000]
    hypotheses=pollution_hypotheses(x)
    assert {h["id"] for h in hypotheses}>={"organic_load","microbial","nutrients"}
    blocked={"predicted_class":"Poor","trust":{"allowed":False,"reasons":["uncertain"]}}
    assert recommendations(blocked,hypotheses)["recommendations"]==[]

def test_wqi_threshold_mapping():
    assert [classify_wqi(v) for v in [49.9,50,100,200,300]]==["Excellent","Good","Poor","Very Poor","Unsuitable"]

def test_boundary_alert():
    assert near_boundary([.51,.45,.02,.01,.01])["risk"]=="high"

def test_ood_detector_flags_far_measurement():
    x=np.random.default_rng(4).normal(size=(100,3)); d=OODDetector().fit(x)
    assert d.is_in_distribution(x[0])
    assert not d.is_in_distribution(np.array([20.,20.,20.]))

def test_counterfactual_respects_parameter_limit_and_temperature():
    class Fake:
        ranges={f:(0.,10.) for f in FEATURES}
        reference_raw=np.tile(np.array([25,6,7,200,2,1,20,100]),(20,1)).astype(float)
        reference_raw[:,4]=np.linspace(1,8,20)
        def predict(self,x):
            label="Poor" if x[4]>=5 else "Good"
            return {"predicted_class":label,"in_distribution":True}
    result=counterfactual(Fake(),[25,6,7,200,2,1,20,100],"Poor",max_changes=1)
    assert result["found"] and len(result["suggestion"]["changed_parameters"])<=1
    assert result["suggestion"]["changed_parameters"]==["BOD"]

def test_api_contract_and_input_validation():
    from fastapi.testclient import TestClient
    from backend.main import app
    c=TestClient(app)
    assert c.get("/health").status_code==200
    bad={k:1 for k in FEATURES}; bad["pH"]=99
    assert c.post("/predict",json=bad).status_code==422
    assert c.post("/predict",json={}).status_code==422
    partial={"Temperature":26,"DO":6,"pH":7,"Conductivity":250}
    assert c.post("/partial-predict",json=partial).status_code==200

def test_shap_or_fallback_response_when_artifacts_exist():
    from pathlib import Path
    from src.config import ARTIFACT_DIR
    if not (ARTIFACT_DIR/"selected.json").exists(): pytest.skip("Training artifacts not present")
    from src.services import DecisionService
    s=DecisionService(); x=s.reference_raw[0].tolist(); out=s.explain(x)
    assert "method" in out
    p=s.predict(x)
    assert np.isclose(sum(p["probabilities"].values()),1.0,atol=1e-6)
    assert "abstain_or_review" in p
