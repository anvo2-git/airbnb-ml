"""
Streamlit app. Run with: streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    load_raw_listings, engineer_features, split_data,
    build_preprocessor, _add_spatial_neighbours, haversine,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, CLEAN_NUMERIC_FEATURES,
    load_config,
)
from src.models.classification import compute_investment_target, compute_occupancy_target

MODELS_DIR = PROJECT_ROOT / "models"

# matplotlib global style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": False,
})

# streamlit won't let you override fonts with normal CSS because it uses
# hashed class names that change between versions. the nuclear option is
# to target literally everything with * and use !important.
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Sans+Pro:wght@400;600&display=swap');

/* body text - everything */
* { font-family: 'Source Sans Pro', 'Helvetica Neue', sans-serif; }

/* table styling */
.stDataFrame table { border-collapse: collapse !important; }
.stDataFrame th {
    font-weight: 700 !important;
    background-color: #f0f0f0 !important;
    border-bottom: 2px solid #ccc !important;
}
.stDataFrame tr:nth-child(even) { background-color: #f9f9f9 !important; }
.stDataFrame tr:nth-child(odd) { background-color: #ffffff !important; }

/* tab labels */
.stTabs [data-baseweb="tab"] { font-family: 'Times New Roman', Times, serif !important; font-size: 1.05rem !important; }

/* headings via custom div class - streamlit can't strip this */
.tnr-h1 { font-family: 'Times New Roman', Times, serif !important; font-size: 2.2rem !important; font-weight: 700 !important; margin-bottom: 0.5rem !important; }
.tnr-h2 { font-family: 'Times New Roman', Times, serif !important; font-size: 1.7rem !important; font-weight: 600 !important; margin-bottom: 0.5rem !important; }
.tnr-h3 { font-family: 'Times New Roman', Times, serif !important; font-size: 1.3rem !important; font-weight: 600 !important; margin-bottom: 0.4rem !important; }
</style>
"""


def tnr(text, level=2):
    """Render a heading in Times New Roman using a CSS class."""
    return f"<div class='tnr-h{level}'>{text}</div>"


@st.cache_data
def load_data():
    df = load_raw_listings()
    eng = engineer_features(df)
    train, val, test = split_data(eng)
    train, val, test = _add_spatial_neighbours(train, val, test)
    return df, eng, train, val, test


@st.cache_resource
def load_models():
    models = {}
    for name in [
        "regression_xgb", "classification_proxy", "classification_occupancy",
        "classification_occupancy_aug", "regression_for_classification",
        "clustering_kmeans", "clustering_tree",
        "preprocessor_regression", "preprocessor_classification",
        "preprocessor_occupancy", "preprocessor_reg_for_cls",
        "proxy_threshold", "occupancy_threshold",
    ]:
        path = MODELS_DIR / f"{name}.joblib"
        if path.exists():
            models[name] = joblib.load(path)
    return models


def color_direction(val):
    if val == "+":
        return "color: darkgreen; font-weight: bold"
    elif val == "-":
        return "color: red; font-weight: bold"
    return ""


def styled_table(df, center=True, width_frac=0.5):
    """Display a dataframe with alternating row colors, centered."""
    styled = df.style.set_properties(**{"text-align": "center"}).set_table_styles([
        {"selector": "th", "props": [("font-weight", "700"), ("background-color", "#f0f0f0"),
                                      ("border-bottom", "2px solid #ccc"), ("text-align", "center")]},
        {"selector": "tr:nth-child(even)", "props": [("background-color", "#f9f9f9")]},
        {"selector": "tr:nth-child(odd)", "props": [("background-color", "#ffffff")]},
    ])
    if center:
        left = (1 - width_frac) / 2
        right = left
        _, col, _ = st.columns([left, width_frac, right])
        with col:
            st.dataframe(styled, use_container_width=True)
    else:
        st.dataframe(styled, use_container_width=True)


def main():
    st.set_page_config(page_title="Airbnb ML - Chicago", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # force TNR on the title via markdown
    st.markdown(tnr("Airbnb Price Prediction & Market Analysis", 1), unsafe_allow_html=True)
    st.write("Chicago short-term rental market, June 2025 snapshot")

    df, eng, train, val, test = load_data()
    models = load_models()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "EDA", "Regression", "Classification",
        "Price Predictor", "Market Segments",
    ])

    # ---- EDA ----
    with tab1:
        st.markdown(tnr("Data Overview"), unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        col1.metric("Listings", f"{len(eng):,}")
        col2.metric("Median Price (USD)", f"${eng['price_clean'].median():.0f}")
        col3.metric("Median Occupancy", f"{eng['estimated_occupancy_l365d'].median():.0f} days")

        st.markdown(tnr("Price Distribution", 3), unsafe_allow_html=True)
        st.write("Capped at $1,000 for visibility. The long tail above this is mostly hotel bulk rates.")

        fig, ax = plt.subplots(figsize=(10, 4))
        prices = eng["price_clean"].clip(upper=1000)
        ax.hist(prices, bins=40, color="#4a90d9", edgecolor="white", linewidth=0.5)
        ax.set_xlabel("Price (USD)", fontsize=11)
        ax.set_ylabel("Number of Listings", fontsize=11)
        ax.set_xlim(0, 1050)
        # nice x ticks
        ax.set_xticks(range(0, 1100, 100))
        ax.set_xticklabels([f"${x}" for x in range(0, 1100, 100)], fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown(tnr("Median Price by Room Type", 3), unsafe_allow_html=True)
        room_stats = eng.groupby("room_type")["price_clean"].agg(["median", "count"])
        room_stats.columns = ["Median Price (USD)", "Count"]
        room_stats.index.name = "Room Type"
        room_stats = room_stats.sort_values("Median Price (USD)", ascending=False)
        room_stats["Median Price (USD)"] = room_stats["Median Price (USD)"].apply(lambda x: f"${x:.0f}")
        room_stats["Count"] = room_stats["Count"].apply(lambda x: f"{x:,}")
        styled_table(room_stats, width_frac=0.35)

        st.markdown(tnr("Median Price by Distance from Downtown", 3), unsafe_allow_html=True)
        eng["dist_bin"] = pd.cut(eng["dist_to_centre"], bins=[0, 2, 5, 8, 12, 30],
                                  labels=["0-2 km", "2-5 km", "5-8 km", "8-12 km", "12+ km"])
        dist_stats = eng.groupby("dist_bin", observed=True)["price_clean"].agg(["median", "count"])
        dist_stats.columns = ["Median Price (USD)", "Count"]
        dist_stats.index.name = "Distance from Downtown"
        dist_stats["Median Price (USD)"] = dist_stats["Median Price (USD)"].apply(lambda x: f"${x:.0f}")
        dist_stats["Count"] = dist_stats["Count"].apply(lambda x: f"{x:,}")
        styled_table(dist_stats, width_frac=0.4)

        st.markdown(tnr("Listing Locations", 3), unsafe_allow_html=True)
        map_data = eng[["latitude", "longitude"]].dropna().sample(min(2000, len(eng)), random_state=42)
        st.map(map_data, size=3, color="#ff000030")

    # ---- REGRESSION ----
    with tab2:
        st.markdown(tnr("Price Prediction"), unsafe_allow_html=True)

        st.markdown(tnr("How we got here", 3), unsafe_allow_html=True)
        ladder = pd.DataFrame({
            "Step": ["Mean Baseline", "Linear Regression", "$5K Price Cap",
                     "Remove Leaky Feature", "Random Forest", "XGBoost (Optuna)", "Test Set"],
            "R2": ["-0.001", "0.718", "0.858", "0.718", "0.817", "0.836", "0.846"],
            "What happened": [
                "Predict the average every time. Everything has to beat this.",
                "Bedrooms, location, room type, amenities. Features carry signal.",
                "51 listings at $40K-$50K were data errors. Removing them helped more than any model change.",
                "price/accommodates was derived from the target itself. Removing it revealed the model had been cheating.",
                "Interactions like room_type x distance matter. Trees capture them, linear models can't.",
                "Optuna searched 100 hyperparameter combos. Modest gain.",
                "Never seen during training or tuning. The number we report.",
            ],
        }).set_index("Step")
        styled_table(ladder, center=False)

        st.markdown(tnr("Test Set Performance", 3), unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("R2", "0.846")
        col2.metric("Within +-15%", "51.0%")
        col3.metric("Median Error", "$22.98")
        col4.metric("MAE", "$50.59")

        st.markdown(tnr("Feature Importance (SHAP)", 3), unsafe_allow_html=True)
        shap_data = pd.DataFrame({
            "Feature": ["accommodates", "bedrooms", "bathrooms", "mean_price_1km",
                        "dist_x_Private_room", "beds", "review_density",
                        "latitude", "amenity_count", "dist_to_centre"],
            "Importance": [0.175, 0.122, 0.106, 0.104, 0.102, 0.051,
                           0.044, 0.041, 0.041, 0.038],
            "Effect": ["+", "+", "+", "+", "-", "+", "-", "+", "+", "-"],
        }).set_index("Feature")
        _, center, _ = st.columns([1, 2, 1])
        with center:
            styled = shap_data.style.map(
                color_direction, subset=["Effect"]
            ).set_properties(**{"text-align": "center"}).set_table_styles([
                {"selector": "th", "props": [("font-weight", "700"), ("background-color", "#f0f0f0")]},
                {"selector": "tr:nth-child(even)", "props": [("background-color", "#f9f9f9")]},
            ])
            st.dataframe(styled, use_container_width=True)
        st.write(
            "Bigger place + better location = higher price. "
            "Private rooms get penalised more the further they are from downtown."
        )

    # ---- CLASSIFICATION ----
    with tab3:
        st.markdown(tnr("Investment Classification"), unsafe_allow_html=True)

        target = st.radio("Target", ["Proxy Revenue", "Occupancy (STR only)"])

        if target == "Proxy Revenue":
            st.markdown(tnr("Proxy Revenue (top quartile)", 3), unsafe_allow_html=True)
            col1, col2, col3 = st.columns(3)
            col1.metric("ROC-AUC (test)", "0.918")
            col2.metric("F1 (t=0.37)", "0.739")
            col3.metric("Positive Rate", "25.5%")

            st.write(
                "**Note:** this target is roughly 63% price prediction. "
                "Raw price alone gets AUC 0.90, so the high number is partly "
                "because the model is just identifying expensive listings."
            )
        else:
            st.markdown(tnr("Occupancy (top quartile, STR only)", 3), unsafe_allow_html=True)
            col1, col2, col3 = st.columns(3)
            col1.metric("ROC-AUC (test)", "0.814")
            col2.metric("+ Regression Features", "0.836")
            col3.metric("Positive Rate", "23.4%")

            st.write(
                "**Regression feeds classification.** Adding the pricing residual "
                "(how over/underpriced a listing is) boosts occupancy prediction by "
                "+0.02 AUC. Overpriced listings just don't book."
            )

        st.markdown(tnr("Precision-Recall Tradeoff", 3), unsafe_allow_html=True)
        st.write(
            "Higher threshold = fewer predictions but more confident. "
            "An investor wants high precision; a host wants high recall."
        )
        threshold = st.slider("Threshold", 0.1, 0.9, 0.37, 0.05)

        threshold_data = {
            0.1: (0.62, 0.87), 0.15: (0.65, 0.86), 0.2: (0.71, 0.83),
            0.25: (0.73, 0.81), 0.3: (0.76, 0.80), 0.35: (0.78, 0.79),
            0.4: (0.80, 0.77), 0.45: (0.82, 0.74), 0.5: (0.83, 0.72),
            0.55: (0.84, 0.71), 0.6: (0.84, 0.71), 0.65: (0.85, 0.67),
            0.7: (0.85, 0.65), 0.75: (0.87, 0.62), 0.8: (0.89, 0.60),
            0.85: (0.92, 0.55), 0.9: (0.94, 0.50),
        }
        nearest = min(threshold_data.keys(), key=lambda x: abs(x - threshold))
        prec, rec = threshold_data[nearest]
        col1, col2, col3 = st.columns(3)
        col1.metric("Precision", f"{prec:.0%}")
        col2.metric("Recall", f"{rec:.0%}")
        col3.metric("F1", f"{2*prec*rec/(prec+rec):.0%}")

    # ---- PRICE PREDICTOR ----
    with tab4:
        st.markdown(tnr("Try it yourself"), unsafe_allow_html=True)
        st.write("Enter some listing details and see what the model predicts.")

        col1, col2 = st.columns(2)

        with col1:
            room_type = st.selectbox("Room Type", ["Entire home/apt", "Private room", "Shared room", "Hotel room"])
            property_type = st.selectbox("Property Type", [
                "Entire rental unit", "Entire condo", "Entire home",
                "Private room in rental unit", "Private room in home",
                "Entire guest suite", "Entire townhouse",
            ])
            accommodates = st.slider("Accommodates", 1, 16, 4)
            bedrooms = st.slider("Bedrooms", 0, 10, 2)
            beds = st.slider("Beds", 1, 10, 2)
            bathrooms = st.slider("Bathrooms", 0.5, 5.0, 1.0, 0.5)

        with col2:
            dist_to_centre = st.slider("Distance to Downtown (km)", 0.0, 25.0, 5.0, 0.5)
            amenity_count = st.slider("Number of Amenities", 10, 80, 40)
            minimum_nights = st.slider("Minimum Nights", 1, 30, 2)
            is_superhost = st.checkbox("Superhost")
            instant_bookable = st.checkbox("Instant Bookable")

        if st.button("Predict"):
            cfg = load_config()

            listing = {
                "accommodates": accommodates,
                "bedrooms": bedrooms,
                "beds": beds,
                "bathrooms": bathrooms,
                "minimum_nights": minimum_nights,
                "amenity_count": amenity_count,
                "availability_rate": 0.7,
                "number_of_reviews": 20,
                "review_scores_rating": 4.7,
                "review_scores_accuracy": 4.7,
                "review_scores_cleanliness": 4.7,
                "review_scores_checkin": 4.8,
                "review_scores_communication": 4.8,
                "review_scores_location": 4.7,
                "review_scores_value": 4.6,
                "review_density": 0.05,
                "host_age_days": 2000,
                "host_is_superhost": int(is_superhost),
                "host_identity_verified": 1,
                "host_has_profile_pic": 1,
                "host_response_rate": 95.0,
                "host_listings_count": 3,
                "instant_bookable": int(instant_bookable),
                "dist_to_centre": dist_to_centre,
                "listing_density_1km": 50,
                "mean_price_1km": 5.1,
                "latitude": cfg["city_centre"]["lat"] + (dist_to_centre / 111) * 0.7,
                "longitude": cfg["city_centre"]["lon"] + (dist_to_centre / 85) * 0.7,
                "dist_x_Entire_home_apt": dist_to_centre if room_type == "Entire home/apt" else 0,
                "dist_x_Private_room": dist_to_centre if room_type == "Private room" else 0,
                "dist_x_Shared_room": dist_to_centre if room_type == "Shared room" else 0,
                "dist_x_Hotel_room": dist_to_centre if room_type == "Hotel room" else 0,
                "room_type": room_type,
                "property_type": property_type,
            }

            input_df = pd.DataFrame([listing])
            pp = models["preprocessor_regression"]
            X = pp.transform(input_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])

            reg = models["regression_xgb"]
            log_pred = reg.predict(X)[0]
            price = np.expm1(log_pred)

            st.success(f"**Predicted Price: ${price:.0f} / night**")
            st.write(f"Expected range: ${price-23:.0f} - ${price+23:.0f} (median model error is +-$23)")

            st.markdown(tnr("Why this price?", 3), unsafe_allow_html=True)
            factors = []
            if room_type == "Private room":
                factors.append(("Private room (vs entire home)", "lowers price by roughly $40-$80"))
            if dist_to_centre < 3:
                factors.append(("Very close to downtown", "adds roughly $30-$60"))
            elif dist_to_centre > 10:
                factors.append(("Far from downtown", "lowers price by roughly $20-$40"))
            if bedrooms >= 3:
                factors.append((f"{bedrooms} bedrooms", "adds roughly $40-$80"))
            if amenity_count > 50:
                factors.append(("Lots of amenities", "adds roughly $10-$20"))
            if is_superhost:
                factors.append(("Superhost", "adds roughly $5-$15"))

            if factors:
                for factor, impact in factors:
                    st.write(f"- **{factor}**: {impact}")
            else:
                st.write("Pretty average listing. Price is near the market median.")

    # ---- MARKET SEGMENTS ----
    with tab5:
        st.markdown(tnr("Market Segments"), unsafe_allow_html=True)
        st.write("K-Means clustering (K=4) on listing features.")

        cluster_profiles = pd.DataFrame({
            "Segment": ["Budget Rooms", "Luxury Large", "Downtown Pro", "Suburban Individual"],
            "% of Listings": ["17%", "12%", "34%", "38%"],
            "Room Type": ["98% Private room", "100% Entire home", "84% Entire home", "100% Entire home"],
            "Median Price": ["$63", "$518", "$219", "$145"],
            "Guests": [2, 12, 4, 4],
            "Dist to Downtown": ["9.2 km", "4.7 km", "3.3 km", "10.4 km"],
            "Median Occupancy": ["66 days", "102 days", "126 days", "108 days"],
            "% Highly Occupied": ["14.3%", "22.0%", "33.0%", "25.3%"],
        }).set_index("Segment")
        styled_table(cluster_profiles, center=False)

        st.write(
            "**The Downtown Professional segment has the highest occupancy (33%)** "
            "despite not being the most expensive. Moderate pricing + good location "
            "+ professional management seems to be the winning formula."
        )

        st.markdown(tnr("The 4.7x Occupancy Gap", 3), unsafe_allow_html=True)
        st.write(
            "Outcome-informed clustering revealed two groups of roughly 1,200 listings each "
            "that are nearly identical on paper: same median price (around $168/night), "
            "same distance from downtown (about 5.5 km), same number of bedrooms. "
            "Yet one group averages **224 occupied days/year** and the other just **48 days**."
        )
        st.write(
            "The difference comes down to things we can't measure in a spreadsheet: "
            "photo quality, how quickly the host responds, pricing strategy, "
            "and guest experience. This gap is the hard ceiling for any model "
            "built on tabular listing data alone."
        )


if __name__ == "__main__":
    main()
