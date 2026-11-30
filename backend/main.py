from functools import lru_cache
from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, model_validator
import math
from src.config import FEATURES, ARTIFACT_DIR
from src.services import DecisionService, pollution_hypotheses, recommendations
from src.counterfactual import counterfactual
from src.data import load_dataset, dataset_summary
from backend.auth import AuthError, revoke_token, signin as auth_signin, signup as auth_signup, user_for_token

app = FastAPI(title="Water Quality Decision Support API", version="0.1.0", description="Research prototype; results require scientific review.")
bearer_scheme = HTTPBearer(auto_error=False)


class SignupRequest(BaseModel):
    email_or_phone: str = Field(min_length=1, max_length=320)
    password: str = Field(min_length=1, max_length=1024)
    confirm_password: str = Field(min_length=1, max_length=1024)


class SigninRequest(BaseModel):
    email_or_phone: str = Field(min_length=1, max_length=320)
    password: str = Field(min_length=1, max_length=1024)


def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme)):
    if credentials is None:
        raise HTTPException(401, "Authentication required.", headers={"WWW-Authenticate": "Bearer"})
    user = user_for_token(credentials.credentials)
    if user is None:
        raise HTTPException(401, "Session is invalid or expired.", headers={"WWW-Authenticate": "Bearer"})
    return user


@app.post("/auth/signup", status_code=201)
def signup(request: SignupRequest):
    try:
        return {"user": auth_signup(request.email_or_phone, request.password, request.confirm_password)}
    except AuthError as exc:
        status = 409 if "already exists" in str(exc) else 400
        raise HTTPException(status, str(exc)) from exc


@app.post("/auth/signin")
def signin(request: SigninRequest):
    try:
        return auth_signin(request.email_or_phone, request.password)
    except AuthError as exc:
        raise HTTPException(401, str(exc), headers={"WWW-Authenticate": "Bearer"}) from exc


@app.get("/auth/me")
def get_authenticated_user(user: dict = Depends(current_user)):
    return {"user": user}


@app.post("/auth/logout")
def logout(credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme), user: dict = Depends(current_user)):
    revoke_token(credentials.credentials)
    return {"logged_out": True}

class Measurement(BaseModel):
    Temperature: float = Field(ge=0, le=60)
    DO: float = Field(ge=0, le=30)
    pH: float = Field(ge=0, le=14)
    Conductivity: float = Field(ge=0)
    BOD: float = Field(ge=0)
    Nitrate: float = Field(ge=0)
    Fecal_Coliform: float = Field(ge=0)
    Total_Coliform: float = Field(ge=0)
    @model_validator(mode="after")
    def values_must_be_finite(self):
        if any(not math.isfinite(getattr(self,k)) for k in FEATURES): raise ValueError("All measurements must be finite numbers.")
        return self
    def values(self): return [getattr(self, k) for k in FEATURES]

class CounterfactualRequest(Measurement):
    target_class: str | None = None
    max_changes: int = Field(default=2, ge=1, le=3)

class PartialMeasurement(BaseModel):
    Temperature: float = Field(ge=0,le=60)
    DO: float = Field(ge=0,le=30)
    pH: float = Field(ge=0,le=14)
    Conductivity: float = Field(ge=0)
    @model_validator(mode="after")
    def values_must_be_finite(self):
        if any(not math.isfinite(getattr(self,k)) for k in ["Temperature","DO","pH","Conductivity"]): raise ValueError("All measurements must be finite numbers.")
        return self

@lru_cache(maxsize=1)
def service():
    try: return DecisionService()
    except Exception as e: raise HTTPException(503, f"Model artifacts are missing or invalid. Train with `python scripts/train.py` first. Details: {e}")

@app.get("/health")
def health(): return {"status": "ok", "artifacts_present": (ARTIFACT_DIR / "selected.json").exists()}

@app.get("/model-info")
def model_info():
    s = service(); return {"selected_model": s.name, "features": FEATURES, "classes": ["Excellent", "Good", "Poor", "Very Poor", "Unsuitable"], "artifact_version": 1}

@app.post("/validate-input")
def validate_input(measurement: Measurement):
    pred = service().predict(measurement.values()); return {"valid": True, "in_distribution": pred["in_distribution"], "range_warnings": pred["range_warnings"]}

@app.post("/predict")
def predict(measurement: Measurement): return service().predict(measurement.values())

@app.post("/what-if")
def what_if(measurement: Measurement): return {"simulation": True, **service().predict(measurement.values())}

@app.post("/partial-predict")
def partial_predict(measurement:PartialMeasurement):
    try:
        from src.partial import PartialSensorService
        return PartialSensorService().predict([measurement.Temperature,measurement.DO,measurement.pH,measurement.Conductivity])
    except Exception as e: raise HTTPException(503,f"Four-sensor model artifact unavailable. Run `python scripts/experiments.py`. Details: {e}")

@app.post("/explain")
def explain(measurement: Measurement): return service().explain(measurement.values())

@app.post("/pollution-drivers")
def pollution(measurement: Measurement):
    s=service();p=s.predict(measurement.values())
    if not p["trust"]["allowed"]: return {"model_evidence":p,"rule_based_environmental_inference":[],"blocked":True,"reasons":p["trust"]["reasons"]}
    return {"model_evidence":p,"rule_based_environmental_inference":pollution_hypotheses(measurement.values()),"blocked":False}

@app.post("/recommendation")
def recommendation(measurement: Measurement):
    s = service(); p = s.predict(measurement.values()); return recommendations(p, pollution_hypotheses(measurement.values()))

@app.post("/counterfactual")
def what_if_counterfactual(req: CounterfactualRequest):
    try:
        s=service();p=s.predict(req.values())
        if not p["trust"]["allowed"]: return {"blocked":True,"message":"AI result requires additional verification.","reasons":p["trust"]["reasons"]}
        return counterfactual(s, req.values(), req.target_class, req.max_changes)
    except ValueError as e: raise HTTPException(422, str(e))

@app.get("/metrics")
def metrics():
    p = ARTIFACT_DIR / "metrics.json"
    if not p.exists(): raise HTTPException(503, "Metrics unavailable; train models first.")
    import json
    return json.loads(p.read_text(encoding="utf-8"))

@app.get("/dataset-summary")
def summary():
    try: return dataset_summary(load_dataset())
    except Exception as e: raise HTTPException(500, f"Dataset summary unavailable: {e}")
