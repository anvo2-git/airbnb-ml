"""
Downloads the Inside Airbnb dataset and does some basic validation.
Run this first before anything else.
"""

import gzip
from pathlib import Path

import pandas as pd
import requests
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# columns we actually use downstream. if any are missing
# the dataset format probably changed and things will break
EXPECTED_COLUMNS = [
    "id", "name", "host_id", "host_since", "neighbourhood_cleansed",
    "latitude", "longitude", "property_type", "room_type", "accommodates",
    "bathrooms_text", "bedrooms", "beds", "amenities", "price",
    "minimum_nights", "maximum_nights", "number_of_reviews",
    "review_scores_rating", "availability_30", "availability_365",
    "first_review", "last_review",
]


def load_config():
    with open(PROJECT_ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def download_csv(url, dest):
    """Download a CSV file. Handles .gz compression."""
    print(f"Downloading {url}...")
    resp = requests.get(url, timeout=120)
    resp.raise_for_status()

    if url.endswith(".gz"):
        raw = gzip.decompress(resp.content)
        dest = dest.with_suffix("")  # listings.csv.gz -> listings.csv
        dest.write_bytes(raw)
    else:
        dest.write_bytes(resp.content)

    mb = dest.stat().st_size / 1e6
    print(f"Saved to {dest} ({mb:.1f} MB)")
    return dest


def validate(df):
    """Make sure the dataset has the columns we need."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    print(f"Validation passed: {len(df)} rows, {len(df.columns)} columns")


def run():
    cfg = load_config()
    raw_dir = PROJECT_ROOT / cfg["paths"]["raw"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    listings_path = download_csv(cfg["data_url"], raw_dir / "listings.csv.gz")

    df = pd.read_csv(listings_path)
    validate(df)

    # quick sanity check
    n_price = df["price"].notna().sum()
    print(f"Price column: {n_price}/{len(df)} non-null")

    return df


if __name__ == "__main__":
    run()
