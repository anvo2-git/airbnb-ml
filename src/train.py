"""
Train everything and save to models/.
Run: python -m src.train
"""

import joblib
from pathlib import Path

import numpy as np
from sklearn.model_selection import cross_val_predict

from src.features import (
    load_raw_listings, engineer_features, split_data,
    prepare_datasets, build_preprocessor, _add_spatial_neighbours,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, CLEAN_NUMERIC_FEATURES,
    load_config,
)
from src.models.regression import build_model as build_reg_model
from src.models.classification import (
    build_model as build_cls_model,
    compute_investment_target, compute_occupancy_target,
)
from src.models.clustering import build_kmeans, explain_clusters

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def train_all():
    cfg = load_config()
    models_dir = PROJECT_ROOT / cfg["paths"]["models"]
    models_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw_listings()
    eng = engineer_features(df)

    # --- regression ---
    print("=" * 50)
    print("  Training regression model")
    print("=" * 50)

    train, val, test = split_data(eng)
    train, val, test = _add_spatial_neighbours(train, val, test)

    pp_reg = build_preprocessor()
    X_train = pp_reg.fit_transform(train[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    y_train = train["log_price"].values

    reg_model = build_reg_model()
    reg_model.fit(X_train, y_train)

    joblib.dump(reg_model, models_dir / "regression_xgb.joblib")
    joblib.dump(pp_reg, models_dir / "preprocessor_regression.joblib")
    print("  Saved regression model")

    # --- classification (proxy revenue) ---
    print("\n" + "=" * 50)
    print("  Training classification (proxy revenue)")
    print("=" * 50)

    pp_cls = build_preprocessor(numeric_features=CLEAN_NUMERIC_FEATURES)
    X_cls_train = pp_cls.fit_transform(train[CLEAN_NUMERIC_FEATURES + CATEGORICAL_FEATURES])

    y_proxy_train, proxy_threshold, _ = compute_investment_target(train)

    cls_proxy = build_cls_model()
    cls_proxy.fit(X_cls_train, y_proxy_train)

    joblib.dump(cls_proxy, models_dir / "classification_proxy.joblib")
    joblib.dump(pp_cls, models_dir / "preprocessor_classification.joblib")
    joblib.dump(proxy_threshold, models_dir / "proxy_threshold.joblib")
    print(f"  Saved (threshold=${proxy_threshold:.0f})")

    # --- classification (occupancy, short-term only) ---
    print("\n" + "=" * 50)
    print("  Training classification (occupancy)")
    print("=" * 50)

    str_only = eng[eng["minimum_nights"] <= 30].copy()
    train_str, val_str, test_str = split_data(str_only)
    train_str, val_str, test_str = _add_spatial_neighbours(train_str, val_str, test_str)

    pp_occ = build_preprocessor(numeric_features=CLEAN_NUMERIC_FEATURES)
    X_occ_train = pp_occ.fit_transform(train_str[CLEAN_NUMERIC_FEATURES + CATEGORICAL_FEATURES])

    y_occ_train, occ_threshold = compute_occupancy_target(train_str)

    cls_occ = build_cls_model()
    cls_occ.fit(X_occ_train, y_occ_train)

    # the augmented version uses regression predictions as extra features
    # (this is the "regression feeds classification" idea)
    pp_reg_str = build_preprocessor()
    X_reg_str = pp_reg_str.fit_transform(train_str[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    y_price_str = train_str["log_price"].values

    reg_for_cls = build_reg_model()
    oof_price = cross_val_predict(reg_for_cls, X_reg_str, y_price_str, cv=5)
    reg_for_cls.fit(X_reg_str, y_price_str)

    train_resid = y_price_str - oof_price
    X_occ_aug = np.hstack([X_occ_train, train_resid.reshape(-1, 1), oof_price.reshape(-1, 1)])

    cls_occ_aug = build_cls_model()
    cls_occ_aug.fit(X_occ_aug, y_occ_train)

    joblib.dump(cls_occ, models_dir / "classification_occupancy.joblib")
    joblib.dump(cls_occ_aug, models_dir / "classification_occupancy_aug.joblib")
    joblib.dump(reg_for_cls, models_dir / "regression_for_classification.joblib")
    joblib.dump(pp_occ, models_dir / "preprocessor_occupancy.joblib")
    joblib.dump(pp_reg_str, models_dir / "preprocessor_reg_for_cls.joblib")
    joblib.dump(occ_threshold, models_dir / "occupancy_threshold.joblib")
    print(f"  Saved (threshold={occ_threshold:.0f} days)")

    # --- clustering ---
    print("\n" + "=" * 50)
    print("  Training clustering")
    print("=" * 50)

    km, labels = build_kmeans(X_cls_train, n_clusters=4)

    feature_names = CLEAN_NUMERIC_FEATURES + \
        pp_cls.named_transformers_["cat"]["encoder"].get_feature_names_out(
            CATEGORICAL_FEATURES
        ).tolist()

    dt, tree_text, dt_acc = explain_clusters(X_cls_train, labels, feature_names)

    joblib.dump(km, models_dir / "clustering_kmeans.joblib")
    joblib.dump(dt, models_dir / "clustering_tree.joblib")
    print(f"  Saved K-Means + decision tree (acc={dt_acc:.1%})")

    print(f"\nDone. Models saved to {models_dir}/")


if __name__ == "__main__":
    train_all()
