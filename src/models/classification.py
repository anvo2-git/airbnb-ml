"""
Classification for investment grade / occupancy prediction.

We have two targets:
  - Proxy revenue: price * (30 - availability_30), top quartile
  - Occupancy: estimated_occupancy_l365d, top quartile (STR only)

We use a "clean" feature set here that drops review counts and
availability rate because those leak info about the target.
See FINDINGS.md for the full leakage analysis.
"""

import numpy as np
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    precision_score, recall_score, confusion_matrix, brier_score_loss,
)
from sklearn.calibration import calibration_curve
from xgboost import XGBClassifier


BEST_PARAMS = {
    "learning_rate": 0.1,
    "max_depth": 7,
    "n_estimators": 300,
    "random_state": 42,
    "n_jobs": 1,
    "verbosity": 0,
    "eval_metric": "logloss",
}


def build_model(params=None):
    if params is None:
        params = BEST_PARAMS
    return XGBClassifier(**params)


def evaluate(y_true, y_proba, label="Model", threshold=0.5):
    """Print classification metrics. Returns dict."""
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "model": label,
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "brier": brier_score_loss(y_true, y_proba),
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "threshold": threshold,
    }

    cm = confusion_matrix(y_true, y_pred)

    print(f"\n{'='*50}")
    print(f"  {label}")
    print(f"{'='*50}")
    print(f"  ROC-AUC:    {metrics['roc_auc']:.4f}")
    print(f"  PR-AUC:     {metrics['pr_auc']:.4f}")
    print(f"  Brier:      {metrics['brier']:.4f}")
    print(f"  F1:         {metrics['f1']:.4f}  (threshold={threshold})")
    print(f"  Precision:  {metrics['precision']:.4f}")
    print(f"  Recall:     {metrics['recall']:.4f}")
    print(f"  Confusion:  TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"              FN={cm[1,0]}  TP={cm[1,1]}")

    return metrics


def threshold_analysis(y_true, y_proba):
    """Show how precision/recall change as you move the threshold.
    This is what powers the slider in the webapp."""
    print(f"\n  {'Thresh':>8s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s} {'n_pos':>6s}")
    for thresh in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        pred = (y_proba >= thresh).astype(int)
        if pred.sum() == 0:
            continue
        p = precision_score(y_true, pred, zero_division=0)
        r = recall_score(y_true, pred)
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        print(f"  {thresh:>8.1f} {p:>6.3f} {r:>6.3f} {f1:>6.3f} {pred.sum():>6d}")


def compute_investment_target(df, quantile=0.75, fit_threshold=None):
    """
    Proxy revenue = price * (30 - availability_30).
    Top quartile = "investment grade".

    fit_threshold: pass the training threshold when computing for val/test,
    so you don't peek at the test distribution.
    """
    proxy = df["price_clean"] * (30 - df["availability_30"])
    if fit_threshold is None:
        fit_threshold = proxy.quantile(quantile)
    y = (proxy >= fit_threshold).astype(int).values
    return y, fit_threshold, proxy


def compute_occupancy_target(df, quantile=0.75, fit_threshold=None):
    """Top quartile of estimated occupancy = high occupancy listing."""
    occ = df["estimated_occupancy_l365d"]
    if fit_threshold is None:
        fit_threshold = occ.quantile(quantile)
    y = (occ >= fit_threshold).astype(int).values
    return y, fit_threshold


class MajorityBaseline:
    """Always predict the majority class. Exists to show that
    75% accuracy is meaningless with a 75/25 class split."""

    def __init__(self):
        self.majority_ = None

    def fit(self, X, y):
        self.majority_ = int(y.mean() < 0.5)
        return self

    def predict_proba(self, X):
        n = len(X)
        if self.majority_ == 0:
            return np.column_stack([np.ones(n), np.zeros(n)])
        else:
            return np.column_stack([np.zeros(n), np.ones(n)])
