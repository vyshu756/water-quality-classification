"""Station-grouped cross-validation and four-sensor screening experiment."""
import argparse,json,sys,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd,torch
from sklearn.model_selection import StratifiedGroupKFold,train_test_split
from sklearn.metrics import f1_score
from src.config import FEATURES,PARTIAL_FEATURES,CLASSES,SEED,ARTIFACT_DIR
from src.data import load_dataset
from src.models import DeepMLP,AttNet
from src.preprocessing import WaterPreprocessor
from src.evaluation import classification_metrics
from scripts.train import fit_model
from src.uncertainty import fit_temperature,conformal_quantile,expected_calibration_error
from src.ood import OODDetector
from scipy.special import softmax

def seed(s): random.seed(s);np.random.seed(s);torch.manual_seed(s)
def evaluate_fold(model_cls,features,df,y,tr,te,epochs):
    inner,val=train_test_split(tr,test_size=.15,random_state=SEED,stratify=y[tr])
    X=df[features].to_numpy(float);prep=WaterPreprocessor(features).fit(X[inner]);a=prep.transform(X[inner]);b=prep.transform(X[val]);c=prep.transform(X[te])
    model,_=fit_model(lambda:model_cls(n_features=len(features)),a,y[inner],b,y[val],epochs=epochs,patience=12)
    model.eval()
    with torch.no_grad(): p=torch.softmax(model(torch.tensor(c,dtype=torch.float32)),dim=1).numpy()
    return y[te],p.argmax(1),p
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--folds",type=int,default=3);ap.add_argument("--epochs",type=int,default=80);ap.add_argument("--output",default=str(ARTIFACT_DIR/"research_experiments.json"));args=ap.parse_args()
    df=load_dataset();y=pd.Categorical(df.Water_Quality_Class,categories=CLASSES,ordered=True).codes;groups=df["STATION CODE"].astype(str).to_numpy();cv=StratifiedGroupKFold(n_splits=args.folds,shuffle=True,random_state=SEED)
    report={"station_grouped_cv":{},"partial_sensor_screening":{},"caveat":"Grouped folds reduce station leakage but do not establish temporal or geographic transportability.","epochs_per_fold":args.epochs}
    for name,cls in [("WQ-DeepMLP",DeepMLP),("WQ-AttNet",AttNet)]:
        yt=[];yp=[]; pp=[]
        for fold,(tr,te) in enumerate(cv.split(df,y,groups)):
            seed(SEED+fold);a,b,c=evaluate_fold(cls,FEATURES,df,y,tr,te,args.epochs);yt.extend(a);yp.extend(b);pp.extend(c)
        report["station_grouped_cv"][name]=classification_metrics(np.asarray(yt),np.asarray(yp),np.asarray(pp))
    tr,te=train_test_split(np.arange(len(y)),test_size=.2,random_state=SEED,stratify=y)
    for feat_name,features in [("full_8_features",FEATURES),("sensor_friendly_4_features",PARTIAL_FEATURES)]:
        traincal,cal=train_test_split(tr,test_size=.125,random_state=SEED,stratify=y[tr]);inner,val=train_test_split(traincal,test_size=.15,random_state=SEED,stratify=y[traincal]);X=df[features].to_numpy(float);prep=WaterPreprocessor(features).fit(X[inner]);a=prep.transform(X[inner]);b=prep.transform(X[val]);cc=prep.transform(X[cal]);c=prep.transform(X[te]);seed(SEED)
        model,_=fit_model(lambda:DeepMLP(n_features=len(features)),a,y[inner],b,y[val],epochs=args.epochs,patience=12);model.eval()
        with torch.no_grad(): cal_logits=model(torch.tensor(cc,dtype=torch.float32)).numpy(); test_logits=model(torch.tensor(c,dtype=torch.float32)).numpy()
        temperature=fit_temperature(cal_logits,y[cal]);cal_probs=softmax(cal_logits/temperature,axis=1);q=conformal_quantile(cal_probs,y[cal],.10);probs=softmax(test_logits/temperature,axis=1)
        report["partial_sensor_screening"][feat_name]=classification_metrics(y[te],probs.argmax(1),probs)
        report["partial_sensor_screening"][feat_name]["expected_calibration_error"]=expected_calibration_error(probs,y[te]);report["partial_sensor_screening"][feat_name]["conformal_empirical_coverage_test"]=float(np.mean((1-probs)[np.arange(len(te)),y[te]]<=q));report["partial_sensor_screening"][feat_name]["mean_prediction_set_size_test"]=float((1-probs<=q).sum(1).mean())
        if feat_name=="sensor_friendly_4_features":
            torch.save(model.state_dict(),ARTIFACT_DIR/"partial_sensor.pt");pd.to_pickle(prep,ARTIFACT_DIR/"partial_preprocessor.pkl")
            pd.to_pickle(OODDetector().fit(a),ARTIFACT_DIR/"partial_ood.pkl");pd.to_pickle({f:(float(X[inner,i].min()),float(X[inner,i].max())) for i,f in enumerate(features)},ARTIFACT_DIR/"partial_ranges.pkl")
            np.savez(ARTIFACT_DIR/"partial_reference.npz",X_raw=X[inner]);(ARTIFACT_DIR/"partial_sensor.json").write_text(json.dumps({"features":features,"temperature":temperature,"conformal_q":q,"calibration_method":"temperature scaling and split conformal fitted on reserved calibration subset"},indent=2),encoding="utf-8")
    report["partial_sensor_screening"]["four_sensor_features"]=PARTIAL_FEATURES
    report["partial_sensor_screening"]["interpretation"]="Four-feature model is screening-level; additional laboratory measurements may change class and uncertainty."
    winner=max(report["station_grouped_cv"],key=lambda k:report["station_grouped_cv"][k]["weighted_f1"])
    selected_path=ARTIFACT_DIR/"selected.json"
    if selected_path.exists():
        metadata=json.loads(selected_path.read_text(encoding="utf-8"));metric=json.loads((ARTIFACT_DIR/"metrics.json").read_text(encoding="utf-8"))[winner]
        metadata.update({"model":winner,"temperature":metric["calibration_temperature"],"conformal_q":metric["conformal_quantile_alpha_0_10"],"selection_method":"best pooled weighted F1 from station-grouped stratified CV","selection_scores":{k:v["weighted_f1"] for k,v in report["station_grouped_cv"].items()}})
        selected_path.write_text(json.dumps(metadata,indent=2),encoding="utf-8")
        report["selected_model_by_station_grouped_cv"]=winner
    out=Path(args.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(report,indent=2),encoding="utf-8");print(json.dumps(report,indent=2))
if __name__=="__main__":main()
