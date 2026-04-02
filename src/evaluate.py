"""
Run the final test-set evaluation. This should only be run once,
after everything else is done. The numbers this prints are what
go in the README.

Run: python -m src.evaluate
"""

import joblib
from pathlib import Path

import numpy as np

from src.features import (
    load_raw_listings, engineer_features, split_data,
    build_preprocessor, _add_spatial_neighbours,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, CLEAN_NUMERIC_FEATURES,
    load_config,
)
from src.models.regression import evaluate as reg_evaluate, build_model as build_reg_model
from src.models.classification import (
    evaluate as cls_evaluate,
    compute_investment_target, compute_occupancy_target,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def evaluate_all():
    cfg = load_config()
    models_dir = PROJECT_ROOT / cfg["paths"]["models"]

    df = load_raw_listings()
    eng = engineer_features(df)

    # full data
    train, val, test = split_data(eng)
    train, val, test = _add_spatial_neighbours(train, val, test)

    # short-term only
    str_eng = eng[eng["minimum_nights"] <= 30].copy()
    train_str, val_str, test_str = split_data(str_eng)
    train_str, val_str, test_str = _add_spatial_neighbours(train_str, val_str, test_str)

    print("=" * 70)
    print("  FINAL TEST SET EVALUATION")
    print("=" * 70)

    # regression
    print(f"\n{'='*70}")
    print(f"  REGRESSION")
    print(f"{'='*70}")

    reg_model = joblib.load(models_dir / "regression_xgb.joblib")
    pp_reg = joblib.load(models_dir / "preprocessor_regression.joblib")

    X_test = pp_reg.transform(test[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    y_test = test["log_price"].values

    reg_evaluate(y_test, reg_model.predict(X_test), "XGBoost (Optuna)")

    abs_err = np.abs(np.expm1(y_test) - np.expm1(reg_model.predict(X_test)))
    print(f"  Median dollar error: ${np.median(abs_err):.2f}")

    # classification: proxy revenue
    print(f"\n{'='*70}")
    print(f"  CLASSIFICATION: Proxy Revenue")
    print(f"{'='*70}")

    cls_proxy = joblib.load(models_dir / "classification_proxy.joblib")
    pp_cls = joblib.load(models_dir / "preprocessor_classification.joblib")
    proxy_threshold = joblib.load(models_dir / "proxy_threshold.joblib")

    X_cls_test = pp_cls.transform(test[CLEAN_NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    y_proxy_test, _, _ = compute_investment_target(test, fit_threshold=proxy_threshold)

    proba_proxy = cls_proxy.predict_proba(X_cls_test)[:, 1]
    cls_evaluate(y_proxy_test, proba_proxy, "Proxy Revenue", threshold=0.37)

    # classification: occupancy (short-term only)
    print(f"\n{'='*70}")
    print(f"  CLASSIFICATION: Occupancy")
    print(f"{'='*70}")

    cls_occ = joblib.load(models_dir / "classification_occupancy.joblib")
    pp_occ = joblib.load(models_dir / "preprocessor_occupancy.joblib")
    occ_threshold = joblib.load(models_dir / "occupancy_threshold.joblib")

    X_occ_test = pp_occ.transform(test_str[CLEAN_NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    y_occ_test, _ = compute_occupancy_target(test_str, fit_threshold=occ_threshold)

    proba_occ = cls_occ.predict_proba(X_occ_test)[:, 1]
    cls_evaluate(y_occ_test, proba_occ, "Occupancy", threshold=0.25)

    # classification: occupancy + regression features
    print(f"\n{'='*70}")
    print(f"  CLASSIFICATION: Occupancy + Regression Features")
    print(f"{'='*70}")

    cls_aug = joblib.load(models_dir / "classification_occupancy_aug.joblib")
    reg_for_cls = joblib.load(models_dir / "regression_for_classification.joblib")
    pp_reg_str = joblib.load(models_dir / "preprocessor_reg_for_cls.joblib")

    X_reg_test = pp_reg_str.transform(test_str[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    pred_price = reg_for_cls.predict(X_reg_test)
    test_resid = test_str["log_price"].values - pred_price

    X_occ_aug_test = np.hstack([X_occ_test, test_resid.reshape(-1, 1), pred_price.reshape(-1, 1)])
    proba_aug = cls_aug.predict_proba(X_occ_aug_test)[:, 1]
    cls_evaluate(y_occ_test, proba_aug, "Occupancy + Reg", threshold=0.25)


if __name__ == "__main__":
    evaluate_all()
