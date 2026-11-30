import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score, confusion_matrix,
                             cohen_kappa_score, log_loss)
from .config import CLASSES

def classification_metrics(y_true, y_pred, probabilities=None):
    p,r,f,_=precision_recall_fscore_support(y_true,y_pred,labels=np.arange(5),zero_division=0)
    diff=np.abs(np.asarray(y_true)-np.asarray(y_pred))
    result={"accuracy":float(accuracy_score(y_true,y_pred)),"weighted_precision":float(precision_recall_fscore_support(y_true,y_pred,average="weighted",zero_division=0)[0]),
      "weighted_recall":float(precision_recall_fscore_support(y_true,y_pred,average="weighted",zero_division=0)[1]),
      "weighted_f1":float(precision_recall_fscore_support(y_true,y_pred,average="weighted",zero_division=0)[2]),
      "macro_f1":float(f1_score(y_true,y_pred,average="macro",zero_division=0)),"per_class":{c:{"precision":float(p[i]),"recall":float(r[i]),"f1":float(f[i])} for i,c in enumerate(CLASSES)},
      "confusion_matrix":confusion_matrix(y_true,y_pred,labels=np.arange(5)).tolist(),"mean_absolute_class_error":float(diff.mean()),
      "off_by_one_rate":float((diff==1).mean()),"off_by_two_or_more_rate":float((diff>=2).mean()),"quadratic_weighted_kappa":float(cohen_kappa_score(y_true,y_pred,labels=np.arange(5),weights="quadratic"))}
    if probabilities is not None: result["log_loss"]=float(log_loss(y_true,probabilities,labels=np.arange(5)))
    return result

def bootstrap_interval(values, statistic=np.mean, repetitions=1000, seed=42):
    rng=np.random.default_rng(seed); arr=np.asarray(values); stats=[statistic(rng.choice(arr,len(arr),replace=True)) for _ in range(repetitions)]
    return [float(np.quantile(stats,.025)),float(np.quantile(stats,.975))]

def bootstrap_metric_interval(y_true, y_pred, metric, repetitions=1000, seed=42):
    from sklearn.metrics import f1_score, accuracy_score
    rng=np.random.default_rng(seed); yt=np.asarray(y_true); yp=np.asarray(y_pred); vals=[]
    for _ in range(repetitions):
        ix=rng.integers(0,len(yt),len(yt)); vals.append(metric(yt[ix],yp[ix]))
    return [float(np.quantile(vals,.025)),float(np.quantile(vals,.975))]

def paired_metric_difference_interval(y_true, pred_a, pred_b, metric, repetitions=1000, seed=42):
    rng=np.random.default_rng(seed); yt=np.asarray(y_true); a=np.asarray(pred_a); b=np.asarray(pred_b); values=[]
    for _ in range(repetitions):
        ix=rng.integers(0,len(yt),len(yt)); values.append(metric(yt[ix],b[ix])-metric(yt[ix],a[ix]))
    return [float(np.quantile(values,.025)),float(np.quantile(values,.975))]
