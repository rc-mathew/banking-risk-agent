"""Score one customer and say which features drove the score.

The drivers are not an LLM's guess: they are XGBoost's own per-feature contributions to the
log-odds (`pred_contribs`, the tree SHAP values), mapped back to the original feature names.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parents[3]
# Copied from Bank_GoodCredit_Credit_Risk (sagemaker_package/credit_risk_model.joblib, dc7890b).
MODEL_PATH = PROJECT_ROOT / "models" / "credit_risk_model.joblib"

# Same cut-offs as the GoodCredit API (src/models/predict.py there).
# Illustrative portfolio thresholds, not lending policy.
BAND_CUTOFFS = [(0.20, "Very High"), (0.10, "High"), (0.05, "Medium"), (0.0, "Low")]


def band_for(probability: float) -> str:
    for cutoff, band in BAND_CUTOFFS:
        if probability >= cutoff:
            return band
    return "Low"


def prior_corrected(p: float, scale_pos_weight: float) -> float:
    """Undo the class weighting used in training.

    Weighting bad customers by w multiplies the model's odds by about w, so the raw output of
    a weighted model is not a probability: the average customer scores about 0.42 against a
    4.2% bad rate. Dividing the odds by w gives an estimate on the original scale. It keeps
    the ranking (Gini is unchanged); it is an approximation, not a fitted calibration.
    """
    if scale_pos_weight <= 0:
        return p
    odds = p / (1.0 - p) if p < 1.0 else math.inf
    corrected = odds / scale_pos_weight
    return corrected / (1.0 + corrected)


@dataclass
class Driver:
    feature: str
    value: object
    contribution: float  # change in log-odds; > 0 raises the risk
    supplied: bool = True  # False: not given, so the pipeline imputed it

    @property
    def direction(self) -> str:
        return "raises risk" if self.contribution > 0 else "lowers risk"


@dataclass
class Score:
    model_output: float          # raw predict_proba, inflated by class weighting
    probability: float           # prior-corrected estimate of the bad (30+ DPD) rate
    risk_band: str
    drivers: list[Driver]
    filled: list[str] = field(default_factory=list)  # features not supplied, imputed by the pipeline

    def as_dict(self) -> dict:
        return {
            "model_output": round(self.model_output, 6),
            "probability": round(self.probability, 6),
            "risk_band": self.risk_band,
            "drivers": [
                {"feature": d.feature, "value": _jsonable(d.value),
                 "contribution": round(d.contribution, 4), "direction": d.direction,
                 "supplied": d.supplied}
                for d in self.drivers
            ],
            "features_filled": len(self.filled),
        }


def _jsonable(v):
    if isinstance(v, (np.generic,)):
        v = v.item()
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


class RiskScorer:
    """Wraps the fitted sklearn Pipeline (preprocessor + XGBClassifier)."""

    def __init__(self, path: Path = MODEL_PATH, top_k: int = 5):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # sklearn minor-version pickle warning
            self.pipeline = joblib.load(path)
        self.pre = self.pipeline.named_steps["preprocessor"]
        self.clf = self.pipeline.steps[-1][1]
        self.columns = list(self.pipeline.feature_names_in_)
        self.numeric = list(self.pre.transformers_[0][2])
        self.categorical = list(self.pre.transformers_[1][2])
        self.weight = float(self.clf.get_params().get("scale_pos_weight") or 1.0)
        self.top_k = top_k

    def typical_profile(self) -> dict:
        """A complete customer at the training medians (numeric) and most common values
        (categorical): the starting point for the synthetic test cases."""
        num = self.pre.named_transformers_["numeric"].named_steps["imputer"].statistics_
        cat = self.pre.named_transformers_["categorical"].named_steps["imputer"].statistics_
        profile = {**dict(zip(self.numeric, num)), **dict(zip(self.categorical, cat))}
        return {c: _jsonable(profile[c]) for c in self.columns}

    def validate(self, features: dict) -> list[str]:
        """Problems that make a score meaningless. Missing features are allowed (imputed)."""
        problems = []
        if not isinstance(features, dict) or not features:
            return ["no features supplied"]
        unknown = sorted(set(features) - set(self.columns))
        if unknown:
            problems.append(f"unknown features: {', '.join(unknown[:5])}")
        for name in self.numeric:
            v = features.get(name)
            if v is None:
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                problems.append(f"{name} must be a number, got {v!r}")
            elif not math.isfinite(v):
                problems.append(f"{name} must be finite, got {v!r}")
        return problems

    def score(self, features: dict) -> Score:
        problems = self.validate(features)
        if problems:
            raise ValueError("; ".join(problems))
        row = {c: features.get(c, np.nan) for c in self.columns}
        frame = pd.DataFrame([row])[self.columns]
        for c in self.categorical:
            frame[c] = frame[c].astype(object)
        model_output = float(self.pipeline.predict_proba(frame)[0, 1])
        probability = prior_corrected(model_output, self.weight)

        transformed = self.pre.transform(frame)
        names = list(self.pre.get_feature_names_out())
        contribs = self.clf.get_booster().predict(
            xgb.DMatrix(transformed, feature_names=names), pred_contribs=True
        )[0][:-1]  # last column is the bias
        order = np.argsort(-np.abs(contribs))[: self.top_k]
        drivers = []
        for i in order:
            original = names[i].split("__", 1)[1]
            drivers.append(Driver(original, row[original], float(contribs[i]),
                                  supplied=original in features))
        filled = [c for c in self.columns if c not in features]
        return Score(model_output, probability, band_for(probability), drivers, filled)
