import numpy as np
from scipy.spatial.distance import mahalanobis

class OODDetector:
    def fit(self,x):
        x=np.asarray(x); self.mean_=x.mean(axis=0); cov=np.cov(x,rowvar=False); self.inv_cov_=np.linalg.pinv(cov); d=[mahalanobis(row,self.mean_,self.inv_cov_) for row in x]; self.threshold_=float(np.quantile(d,.99)); return self
    def score(self,x): return float(mahalanobis(np.asarray(x).reshape(-1),self.mean_,self.inv_cov_))
    def is_in_distribution(self,x): return self.score(x)<=self.threshold_
