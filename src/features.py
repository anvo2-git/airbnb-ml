"""
Feature engineering for Airbnb listings.

Everything downstream (training, evaluation, the webapp) imports from here.
If you fix a bug here, it's fixed everywhere.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import BallTree
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config():
    with open(PROJECT_ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def load_raw_listings():
    """Load raw listings CSV."""
    cfg = load_config()
    path = PROJECT_ROOT / cfg["paths"]["raw"] / "listings.csv"
    return pd.read_csv(path)


def clean_price(series):
    """'$1,200.00' -> 1200.0"""
    return (
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype(float)
    )


def parse_amenities(series):
    """Count how many amenities each listing has."""
    def _count(val):
        if pd.isna(val):
            return 0
        try:
            return len(json.loads(val))
        except (json.JSONDecodeError, TypeError):
            return len(str(val).split(","))

    return pd.DataFrame({"amenity_count": series.apply(_count)})


def parse_bathrooms(series):
    """Extract number from strings like '2 baths' or '1.5 shared baths'."""
    def _extract(val):
        if pd.isna(val):
            return np.nan
        match = re.search(r"(\d+\.?\d*)", str(val))
        return float(match.group(1)) if match else np.nan

    return series.apply(_extract)


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Vectorized."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def engineer_features(df):
    """
    All feature engineering in one place.

    Takes the raw dataframe, returns an enriched copy with log_price as target.
    This only does deterministic transforms (no fitting). The stuff that needs
    to be fit on training data (imputation, scaling, encoding) lives in
    build_preprocessor().
    """
    out = df.copy()
    cfg = load_config()

    # price cleanup
    out["price_clean"] = clean_price(out["price"])
    out = out[out["price_clean"] > 0].copy()
    max_price = cfg.get("max_price")
    if max_price:
        out = out[out["price_clean"] <= max_price].copy()
    out["log_price"] = np.log1p(out["price_clean"])

    # bathrooms - the raw data only has a text field like "2 baths"
    out["bathrooms"] = parse_bathrooms(out["bathrooms_text"])

    out["amenity_count"] = parse_amenities(out["amenities"])["amenity_count"]

    out["availability_rate"] = out["availability_365"] / 365.0

    # review density = reviews per day since first review
    out["first_review"] = pd.to_datetime(out["first_review"], errors="coerce")
    out["last_review"] = pd.to_datetime(out["last_review"], errors="coerce")
    out["host_since"] = pd.to_datetime(out["host_since"], errors="coerce")

    reference_date = out["last_review"].max()
    days_since_first = (reference_date - out["first_review"]).dt.days.clip(lower=1)
    out["review_density"] = out["number_of_reviews"] / days_since_first

    out["host_age_days"] = (reference_date - out["host_since"]).dt.days

    # binary host signals (stored as 't'/'f' strings in the raw data)
    out["host_is_superhost"] = (out["host_is_superhost"] == "t").astype(int)
    out["host_identity_verified"] = (out["host_identity_verified"] == "t").astype(int)
    out["host_has_profile_pic"] = (out["host_has_profile_pic"] == "t").astype(int)
    out["instant_bookable"] = (out["instant_bookable"] == "t").astype(int)

    # response rate comes as "95%" string
    out["host_response_rate"] = (
        out["host_response_rate"].astype(str)
        .str.replace("%", "", regex=False)
        .replace("nan", np.nan)
        .astype(float)
    )

    out["host_listings_count"] = out["calculated_host_listings_count"]

    # review subscores - make sure they're numeric
    review_cols = [
        "review_scores_accuracy", "review_scores_cleanliness",
        "review_scores_checkin", "review_scores_communication",
        "review_scores_location", "review_scores_value",
    ]
    for col in review_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    # distance to city centre
    centre = cfg["city_centre"]
    out["dist_to_centre"] = haversine(
        out["latitude"].values, out["longitude"].values,
        centre["lat"], centre["lon"],
    )

    # interaction: distance behaves differently for entire homes vs private rooms
    # (we found this matters empirically - see FINDINGS.md)
    for rt in ["Entire home/apt", "Private room", "Shared room", "Hotel room"]:
        col_name = f"dist_x_{rt.replace(' ', '_').replace('/', '_')}"
        out[col_name] = out["dist_to_centre"] * (out["room_type"] == rt).astype(float)

    return out


# --- feature lists ---
# these get passed to the preprocessor. keeping them here so there's
# one place to look when you want to know what goes into the model.

NUMERIC_FEATURES = [
    # property
    "accommodates", "bedrooms", "beds", "bathrooms",
    "minimum_nights", "amenity_count",
    "availability_rate",
    # reviews
    "number_of_reviews", "review_scores_rating",
    "review_scores_accuracy", "review_scores_cleanliness",
    "review_scores_checkin", "review_scores_communication",
    "review_scores_location", "review_scores_value",
    "review_density",
    # host
    "host_age_days", "host_is_superhost", "host_identity_verified",
    "host_has_profile_pic", "host_response_rate", "host_listings_count",
    "instant_bookable",
    # spatial
    "dist_to_centre", "listing_density_1km", "mean_price_1km",
    "latitude", "longitude",
    # interactions
    "dist_x_Entire_home_apt", "dist_x_Private_room",
    "dist_x_Shared_room", "dist_x_Hotel_room",
]

CATEGORICAL_FEATURES = [
    "room_type",
    "property_type",
]

# for classification we drop review and availability features
# because they leak information about the target (see FINDINGS.md)
CLEAN_NUMERIC_FEATURES = [
    "accommodates", "bedrooms", "beds", "bathrooms",
    "minimum_nights", "amenity_count",
    "host_age_days", "host_is_superhost", "host_identity_verified",
    "host_has_profile_pic", "host_response_rate", "host_listings_count",
    "instant_bookable",
    "dist_to_centre", "listing_density_1km", "mean_price_1km",
    "latitude", "longitude",
    "dist_x_Entire_home_apt", "dist_x_Private_room",
    "dist_x_Shared_room", "dist_x_Hotel_room",
]


def build_preprocessor(numeric_features=None):
    """
    Sklearn ColumnTransformer that handles imputation + scaling + encoding.
    Fit this on training data, then transform val/test with it.
    """
    if numeric_features is None:
        numeric_features = NUMERIC_FEATURES

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer([
        ("num", num_pipe, numeric_features),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
    ])


def split_data(df):
    """70/15/15 train/val/test split. Seed from config."""
    cfg = load_config()
    seed = cfg["split"]["seed"]
    test_size = cfg["split"]["test"]
    val_size = cfg["split"]["val"]

    train_val, test = train_test_split(df, test_size=test_size, random_state=seed)

    # val_size is relative to the original data, so we need to adjust
    val_relative = val_size / (1 - test_size)
    train, val = train_test_split(train_val, test_size=val_relative, random_state=seed)

    return train, val, test


def _add_spatial_neighbours(train, val, test, radius_km=1.0):
    """
    For each listing, count how many other listings are within 1km
    and what their average price is.

    Important: the BallTree is built from training data only.
    Val/test listings look up training neighbours, never their own split.
    This prevents data leakage.
    """
    radius_rad = radius_km / 6371

    train_coords = np.radians(train[["latitude", "longitude"]].values)
    tree = BallTree(train_coords, metric="haversine")
    train_prices = train["log_price"].values

    for split_name, split_df in [("train", train), ("val", val), ("test", test)]:
        coords = np.radians(split_df[["latitude", "longitude"]].values)
        indices = tree.query_radius(coords, r=radius_rad)

        densities = []
        mean_prices = []
        for i, neighbours in enumerate(indices):
            if split_name == "train":
                neighbours = neighbours[neighbours != i]  # don't count yourself
            count = len(neighbours)
            densities.append(count)
            if count > 0:
                mean_prices.append(train_prices[neighbours].mean())
            else:
                mean_prices.append(train_prices.mean())

        split_df["listing_density_1km"] = densities
        split_df["mean_price_1km"] = mean_prices

    return train, val, test


def prepare_datasets(df):
    """
    The full pipeline: raw data -> engineered features -> split -> preprocessed arrays.
    Returns (X_train, X_val, X_test, y_train, y_val, y_test, preprocessor)
    """
    engineered = engineer_features(df)
    train, val, test = split_data(engineered)
    train, val, test = _add_spatial_neighbours(train, val, test)

    preprocessor = build_preprocessor()

    X_train = preprocessor.fit_transform(train[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    X_val = preprocessor.transform(val[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
    X_test = preprocessor.transform(test[NUMERIC_FEATURES + CATEGORICAL_FEATURES])

    y_train = train["log_price"].values
    y_val = val["log_price"].values
    y_test = test["log_price"].values

    return X_train, X_val, X_test, y_train, y_val, y_test, preprocessor
