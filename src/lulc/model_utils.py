"""Prediction helpers shared by classification and accuracy assessment (one decision rule everywhere)."""
from __future__ import annotations

import joblib
import numpy as np

from .config import Paths


def load_bundle(paths: Paths) -> dict:
    return joblib.load(paths.models / "random_forest_lulc.joblib")


def predict_proba(bundle: dict, X: np.ndarray) -> np.ndarray:
    """Random Forest class probabilities, optionally corrected for the sampling prior.

    The classifier is trained on a (nearly) class-balanced sample, which makes it behave as if every class were
    equally common. Real land cover is dominated by agriculture, so rare classes (built-up, barren) would be
    over-predicted. The standard correction (Saerens et al., 2002; Bayes' rule) re-weights the posterior by
    prior_real / prior_train and renormalises. The same weights are applied to both years.
    """
    p = bundle["model"].predict_proba(X)
    if bundle.get("prior_correction"):
        w = np.array([bundle["prior_weights"][int(c)] for c in bundle["classes"]], dtype=np.float64)
        p = p * w ** float(bundle.get("prior_alpha", 1.0))   # alpha chosen by spatial CV (see training.py)
        p /= p.sum(axis=1, keepdims=True)
    return p


def predict(bundle: dict, X: np.ndarray) -> np.ndarray:
    classes = np.array(bundle["classes"])
    return classes[predict_proba(bundle, X).argmax(axis=1)]
