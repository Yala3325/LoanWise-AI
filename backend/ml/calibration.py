"""Version-safe probability calibration wrapper compatible with SHAP and LIME."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class CalibratedModelWrapper(BaseEstimator, ClassifierMixin):
    """Wrap a fitted binary classifier with Platt (sigmoid) or Isotonic calibration."""

    def __init__(self, base_estimator, method: str = "sigmoid") -> None:
        self.base_estimator = base_estimator
        self.method = method
        self.calibrator = None
        self.classes_ = np.array([0, 1])

    def fit_calibrator(self, X_val, y_val) -> "CalibratedModelWrapper":
        raw_probs = np.asarray(self.base_estimator.predict_proba(X_val))[:, 1]
        raw_probs = np.clip(raw_probs, 1e-6, 1.0 - 1e-6)

        if self.method == "isotonic":
            cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            cal.fit(raw_probs, np.asarray(y_val))
        else:
            logits = np.log(raw_probs / (1.0 - raw_probs)).reshape(-1, 1)
            cal = LogisticRegression(C=1.0, max_iter=1000)
            cal.fit(logits, np.asarray(y_val))

        self.calibrator = cal
        return self

    def predict_proba(self, X) -> np.ndarray:
        raw_probs = np.asarray(self.base_estimator.predict_proba(X))[:, 1]
        raw_probs = np.clip(raw_probs, 1e-6, 1.0 - 1e-6)

        if self.calibrator is None:
            p1 = raw_probs
        elif self.method == "isotonic":
            p1 = np.clip(self.calibrator.predict(raw_probs), 0.0, 1.0)
        else:
            logits = np.log(raw_probs / (1.0 - raw_probs)).reshape(-1, 1)
            p1 = np.clip(self.calibrator.predict_proba(logits)[:, 1], 0.0, 1.0)

        return np.column_stack([1.0 - p1, p1])

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)


def unwrap_base_estimator(model):
    """Return underlying tree/linear estimator for SHAP explainers."""
    if isinstance(model, CalibratedModelWrapper):
        return model.base_estimator
    return model
