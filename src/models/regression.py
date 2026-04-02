"""
Price prediction with XGBoost.

The hyperparameters below were found with Optuna (100 trials, 5-fold CV).
Final test set: R2 = 0.846, median error = $22.98
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor


# found via optuna - see FINDINGS.md for the search details
BEST_PARAMS = {
    "learning_rate": 0.058,
    "max_depth": 9,
    "n_estimators": 469,
    "min_child_weight": 10,
    "subsample": 0.79,
    "colsample_bytree": 0.76,
    "gamma": 0.009,
    "reg_lambda": 4.4,
    "random_state": 42,
    "n_jobs": 1,
    "verbosity": 0,
}


def build_model(params=None):
    if params is None:
        params = BEST_PARAMS
    return XGBRegressor(**params)


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mae_dollars(y_true_log, y_pred_log):
    """Convert back from log scale and compute MAE in actual dollars."""
    return mean_absolute_error(np.expm1(y_true_log), np.expm1(y_pred_log))


def pct_within_tolerance(y_true_log, y_pred_log, tol=0.15):
    """What % of predictions are within +-15% of the real price?"""
    actual = np.expm1(y_true_log)
    predicted = np.expm1(y_pred_log)
    ratio = np.abs(predicted - actual) / actual.clip(min=1)
    return (ratio <= tol).mean() * 100


def evaluate(y_true, y_pred, label="Model"):
    """Print all the metrics we care about. Returns them as a dict too."""
    metrics = {
        "model": label,
        "rmse_log": rmse(y_true, y_pred),
        "mae_dollars": mae_dollars(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
        "pct_within_15": pct_within_tolerance(y_true, y_pred),
    }
    print(f"\n{'='*50}")
    print(f"  {label}")
    print(f"{'='*50}")
    print(f"  RMSE (log price):    {metrics['rmse_log']:.4f}")
    print(f"  MAE (dollars):       ${metrics['mae_dollars']:.2f}")
    print(f"  R2:                  {metrics['r2']:.4f}")
    print(f"  Within +-15%:        {metrics['pct_within_15']:.1f}%")
    return metrics


class MeanBaseline:
    """Dumb baseline: always predict the training mean. Everything else
    has to beat this or it's not worth the complexity."""

    def __init__(self):
        self.mean_ = None

    def fit(self, X, y):
        self.mean_ = y.mean()
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)
