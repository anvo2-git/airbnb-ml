# Airbnb Price Prediction & Market Analysis

A hedonic pricing system for the Chicago short-term rental market. We look to:
- Predict nightly price
- Classify investment potential
- Segment the market into interpretable clusters

Built on [Inside Airbnb](http://insideairbnb.com/) data (8,604 listings, June 2025 snapshot).

## The Hedonic Pricing Framework

The price of a listing reflects the implicit sum of its constituent attributes. A bedroom adds $X, downtown location adds $Y, superhost status adds $Z. SHAP values estimate these implicit attribute prices directly.

The system answers three layered questions:

1. **What drives price?** (regression) -- Given a listing's attributes, what should the nightly price be?
2. **Is this a good investment?** (classification) -- Will this listing achieve high occupancy or revenue?
3. **What does the market look like?** (clustering) -- What are the natural market segments?

## Results

### Final Test Set

| Task | Metric | Result |
|------|--------|--------|
| Price prediction | R-squared | **0.846** |
| Price prediction | Within +/-15% | **51.0%** |
| Price prediction | Median error | **$22.98** |
| Revenue classification | ROC-AUC | **0.918** |
| Occupancy classification | ROC-AUC | **0.814** |
| Occupancy + regression features | ROC-AUC | **0.836** |

Multi-seed validation (5 seeds): median R-squared = 0.850, range [0.819, 0.855]. Published Airbnb pricing benchmarks report R-squared 0.70-0.77. Our advantage comes primarily from data cleaning (the $5K price cap is worth +0.14 R-squared) and spatial feature engineering, not model sophistication. The methodology is the contribution.

## Findings

**Spatial features beat neighbourhood labels.** One continuous feature (distance to downtown) outperformed 76 sparse neighbourhood dummies, halving feature count while improving accuracy.

**Regression feeds classification.** The pricing residual (actual - predicted price) improves occupancy AUC by +0.02 on test. Overpriced listings don't book well. The two models are layers of one system.

**What drives price is not what drives occupancy.** Price depends on property attributes (bedrooms, bathrooms, location). Occupancy depends on host behavior (superhost, experience, amenity effort. In other words, a shitty host drives away people regardless of a modern house!). SHAP confirms completely different feature rankings.

**Two sources of leakage detected.** A target-derived feature inflated regression R-squared by 0.14. Superhost status inflated classification AUC by 0.07. Both documented and handled.

**Chicago has two distinct markets.** 68% of which are short-term rentals, remaining 32% long-term (min_nights > 30, median occupancy = 0 days). The cliff at 30 days reflects Chicago's STR licensing regulations.

**Same attributes, 4.7x occupancy gap.** Clustering found ~1,200 listings matched on price and location with wildly different occupancy. The difference is unobservable host behavior. This quantifies the ceiling of tabular ML for this dataset.

**Pricing below neighbourhood median is the strongest occupancy lever.** Underpriced listings have 3.4x the high-occupancy rate of overpriced ones.

See [FINDINGS.md](FINDINGS.md) for the complete research log with all experiments, negative results, and methodology details.

## Architecture

```
src/                    # Source of truth
  features.py           # Feature Engineering
  ingest.py             # Download + validate data
  train.py              # Train models
  evaluate.py           # Final test-set evaluation
  models/
    regression.py       # XGBoost price prediction
    classification.py   # XGBoost investment/occupancy classification
    clustering.py       # K-Means segmentation + decision tree explanation
app/
  streamlit_app.py      # Interactive webapp (imports from src/)
```

## Methodology

- Standard **70/15/15 split**
- Feature engineering fit on training data only
- Optuna HPO (100 trials, 5-fold CV)
- Multi-seed validation reports median and range, not single runs

### Model Progression

| Step | Model | R-squared | Key Insight |
|------|-------|-----------|-------------|
| 0 | Mean baseline | -0.001 | Floor |
| 1 | Linear regression | 0.718 | Basic tabular features and feature engineering |
| -- | $5K price cap | +0.140 | Data cleaning to remove clear outliers |
| 6 | Random Forest | 0.817 | Includes non-linearity |
| 7 | XGBoost (Optuna) | 0.836 | Marginal over RF |
| Test | Final | **0.846** | 

## Known Limitations

- **Static snapshot.** Temporal split shows R-squared drops 0.10 over 3 months. Not enough temporal data for more meaningful time-series analysis.
- **Listed price, not revenue.** Occupancy is a proxy of revenue.
- **No causal inference.**
- **No computer vision.** Photos are a proven signal based on research. This is potential future work.
- **Single city.** Cross-city generalisation is not tested.
- **Superhost leakage.** Strongest classification feature is partially tautological.

## Quick Start

```bash
pip install -r requirements.txt
python -m src.ingest              # Download data
python -m src.train               # Train all models
python -m src.evaluate            # Final test-set evaluation
streamlit run app/streamlit_app.py  # Launch webapp
```

## Dataset

[Inside Airbnb](http://insideairbnb.com/get-the-data/), Chicago, IL, June 2025.
8,604 listings, 79 columns. 7,620 useable rows after cleaning.
