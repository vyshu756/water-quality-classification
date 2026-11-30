import numpy as np
from sklearn.preprocessing import StandardScaler
from .config import FEATURES

LOG_FEATURES = ["Nitrate", "Fecal_Coliform", "Total_Coliform"]

class WaterPreprocessor:
    """Train-only log1p + standard scaling; feature order is persisted with the artifact."""
    def __init__(self, features=None):
        self.features = list(features or FEATURES)
        self.scaler = StandardScaler()
        self.fitted = False
    def transform_raw(self, X):
        arr = np.asarray(X, dtype=float).copy()
        if arr.ndim == 1: arr = arr.reshape(1, -1)
        if arr.shape[1] != len(self.features): raise ValueError(f"Expected {len(self.features)} features, received {arr.shape[1]}.")
        if not np.isfinite(arr).all(): raise ValueError("Measurements must be finite numbers.")
        if np.any(arr < 0): raise ValueError("Measurements cannot be negative.")
        for feature,low,high in [("Temperature",0,60),("DO",0,30),("pH",0,14)]:
            if feature in self.features:
                col=arr[:,self.features.index(feature)]
                if np.any((col<low)|(col>high)): raise ValueError(f"{feature} must be between {low} and {high}.")
        for name in LOG_FEATURES:
            if name in self.features: arr[:, self.features.index(name)] = np.log1p(arr[:, self.features.index(name)])
        return arr
    def fit(self, X):
        self.scaler.fit(self.transform_raw(X)); self.fitted = True; return self
    def transform(self, X):
        if not self.fitted: raise RuntimeError("Preprocessor must be fitted on training data first.")
        return self.scaler.transform(self.transform_raw(X)).astype(np.float32)
