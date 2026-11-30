import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

def fit_temperature(logits, y):
    logits=np.asarray(logits); y=np.asarray(y)
    def loss(t):
        p=softmax(logits/t,axis=1); return -np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()
    return float(minimize_scalar(loss,bounds=(.05,20),method="bounded").x)

def expected_calibration_error(probabilities, y, bins=10):
    p=np.asarray(probabilities); conf=p.max(axis=1); pred=p.argmax(axis=1); y=np.asarray(y); ece=0.
    edges=np.linspace(0,1,bins+1)
    for lo,hi in zip(edges[:-1],edges[1:]):
        mask=(conf>=lo)&((conf<hi) if hi<1 else (conf<=hi))
        if mask.any(): ece+=mask.mean()*abs((pred[mask]==y[mask]).mean()-conf[mask].mean())
    return float(ece)

def reliability_bins(probabilities,y,bins=10):
    p=np.asarray(probabilities);conf=p.max(axis=1);pred=p.argmax(axis=1);y=np.asarray(y);edges=np.linspace(0,1,bins+1);out=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        mask=(conf>=lo)&((conf<hi) if hi<1 else (conf<=hi))
        if mask.any(): out.append({"confidence":float(conf[mask].mean()),"accuracy":float((pred[mask]==y[mask]).mean()),"count":int(mask.sum())})
    return out

def conformal_quantile(probabilities,y,alpha=.1):
    scores=1-np.asarray(probabilities)[np.arange(len(y)),np.asarray(y)]
    return float(np.quantile(scores,min(1,np.ceil((len(scores)+1)*(1-alpha))/len(scores)),method="higher"))

def prediction_set(probabilities,q): return [np.flatnonzero(1-row <= q).tolist() for row in np.asarray(probabilities)]

def uncertainty_summary(probabilities, pred_set):
    p=np.asarray(probabilities); width=len(pred_set); entropy=float(-(p*np.log(np.clip(p,1e-12,1))).sum())
    return {"entropy":entropy,"prediction_set_width":width,"level":"high" if width==0 or width>2 or p.max()<.55 else "moderate" if width>1 or p.max()<.75 else "low"}
