# Airbnb ML Project — Findings & Research Log

## Dataset
- **City:** Chicago, IL
- **Source:** Inside Airbnb (snapshot 2025-06-17)
- **Raw rows:** 8,604 listings, 79 columns
- **Usable rows (price > 0):** ~7,681
- **Splits:** Train 5,376 / Val 1,152 / Test 1,153
- **Preprocessed features:** 92 (12 numeric scaled + ~80 one-hot encoded from room_type and neighbourhood_cleansed)

Dataset size is on the smaller side compared to NYC (~45K) or London (~95K), but well within the range used in published tabular ML work. The Ames Housing benchmark — the most cited housing ML dataset — has only ~1,460 training rows.

## Regression Complexity Ladder

### Step 0 — Mean Baseline
Always predicts the training mean of log(price).

| Metric | Train | Val |
|--------|-------|-----|
| RMSE (log price) | 0.9404 | 0.9334 |
| MAE (dollars) | $494.31 | $460.19 |
| R² | 0.0000 | -0.0014 |
| Within ±15% | 14.3% | 14.6% |

This is the floor. No information from features is used. Off by ~$460 on average, only 14.6% of predictions within 15% of actual. Every subsequent model must beat this.

### Step 1 — Linear Regression (engineered features + scaling)
Plain `LinearRegression()`, no regularization. 92 features (12 numeric + ~80 one-hot).

| Metric | Train | Val |
|--------|-------|-----|
| RMSE (log price) | 0.4772 | 0.4975 |
| MAE (dollars) | $1,195.46 | $1,535.57 |
| R² | 0.7426 | 0.7155 |
| Within ±15% | 29.6% | 28.6% |

**Delta from Step 0 → Step 1 (val):**
- RMSE: 0.9334 → 0.4975 (−47% — massive improvement)
- R²: −0.001 → 0.716 (features explain ~72% of log-price variance)
- Within ±15%: 14.6% → 28.6% (doubled)

**Concern:** MAE in dollars actually *increased* ($460 → $1,536). This suggests the model is making large errors on high-priced outliers — when it's wrong in log space on an expensive listing, the dollar error explodes. The RMSE on log scale improved dramatically, which is the primary metric, but the dollar MAE warrants investigation. Likely a few extreme luxury listings are distorting the dollar-scale errors.

**Overfitting:** Train R² (0.74) vs Val R² (0.72) — modest gap. 92 features on 5,376 rows is manageable but regularization (Step 3: Ridge) should help tighten this.

### Diagnostic: Price Distribution & Outlier Analysis

**Price distribution (training set):**

| Stat | Value |
|------|-------|
| Mean | $592 |
| Median | $169 |
| Std | $3,991 |
| Min | $13 |
| Max | $50,328 |
| Skewness (raw) | 11.29 |
| Kurtosis (raw) | 127.95 |
| Skewness (log) | 1.65 |
| Kurtosis (log) | 8.27 |

The distribution is extremely right-skewed (skew=11.3, kurtosis=128). Mean ($592) is 3.5x the median ($169), driven entirely by the upper tail. Log-transform helps (skew drops to 1.65) but doesn't fully normalize — still leptokurtic (kurtosis=8.27 vs 3 for normal).

**The outlier problem is severe:**
- 43 listings (0.8%) are priced above $10,000/night — many at exactly $40,000–$50,000
- These are mostly hotel rooms in Near North Side and Loop, likely nightly rates for bulk/corporate bookings or data entry errors (a "Private room" for 2 guests at $50,109/night is not a real consumer price)
- These 43 listings represent ~0.8% of data but dominate the dollar-scale MAE

**Dollar MAE by price segment (validation):**

| Segment | n | % of data | MAE |
|---------|---|-----------|-----|
| < $75 | 162 | 14.1% | $24 |
| $75–150 | 319 | 27.7% | $39 |
| $150–300 | 404 | 35.1% | $63 |
| $300–1000 | 234 | 20.3% | $175 |
| > $1000 | 33 | 2.9% | **$51,094** |

**The key finding:** median absolute error is only **$41.73**. The mean ($1,536) is inflated by a handful of extreme listings. For 97% of listings (under $1,000), the model's MAE is $24–$175. The 2.9% above $1,000 contribute a MAE of $51K and single-handedly drag the overall mean up.

Max single error: **$697,673** — one prediction is off by nearly $700K in dollar terms.

**Implication:** We should consider either (a) capping/trimming extreme prices (e.g., drop listings above $5,000 as likely erroneous), or (b) reporting median absolute error alongside MAE, or (c) both. The log-scale RMSE (our primary metric) is less affected since it compresses the tail, but the dollar MAE as reported is misleading about typical model performance.

### Diagnostic: Trimming Threshold Experiment

Tested five price caps with linear regression to find the right outlier treatment:

| Threshold | Rows lost | RMSE (log) | R² | MAE mean ($) | MAE median ($) | Within ±15% |
|-----------|-----------|-----------|-----|-------------|---------------|-------------|
| No trim | 0 | 0.498 | 0.716 | $1,536 | $42 | 28.6% |
| ≤ $10,000 | 50 | 0.345 | 0.817 | $62 | $32 | 35.9% |
| **≤ $5,000** | **51** | **0.301** | **0.858** | **$62** | **$26** | **43.0%** |
| ≤ $2,000 | 78 | 0.303 | 0.856 | $79 | $25 | 42.7% |
| ≤ $1,000 | 143 | 0.295 | 0.850 | $58 | $24 | 43.6% |

**Decision: Cap at $5,000.** This is the clear sweet spot:
- Removes only 51 listings (0.7% of data) — almost all the $40K–$50K hotel room garbage
- R² jumps from 0.716 → 0.858 (+0.142)
- RMSE drops 40% (0.498 → 0.301)
- Within ±15% jumps from 28.6% → 43.0%
- Going tighter ($2K, $1K) gives marginal gains but removes legitimate luxury listings

Applied to the pipeline via `max_price: 5000` in config.yaml.

### Step 1 (revised) — Linear Regression (with $5K cap)

| Metric | Val |
|--------|-----|
| RMSE (log price) | 0.3012 |
| MAE (dollars) | $61.66 |
| R² | 0.8583 |
| Within ±15% | 43.0% |

This is now our real linear baseline after trimming.

### Steps 2–4 — Regularized Linear Models

| Model | Best α | RMSE (log) | MAE ($) | R² | Within ±15% |
|-------|--------|-----------|---------|-----|-------------|
| Linear Regression | — | 0.3012 | $61.66 | 0.8583 | 43.0% |
| Ridge (L2) | 10.0 | 0.3000 | $62.11 | 0.8594 | 43.3% |
| Lasso (L1) | 0.001 | 0.3008 | $62.95 | 0.8586 | 42.5% |
| ElasticNet (L1+L2) | 0.01/0.5 | 0.3210 | $70.52 | 0.8390 | 40.4% |

**Finding: Regularization does almost nothing.** Ridge improves RMSE by 0.0012 (noise-level). Lasso is flat. ElasticNet is slightly *worse* — likely over-penalizing at the alpha chosen.

**Why:** The trimming already solved the real problem (outlier-driven instability). With clean data and only 92 features on 5,300+ rows, the model isn't overfitting enough for regularization to help. The train/val gap was already small.

**Lasso insight:** 52 of 92 coefficients were zeroed out (mostly sparse neighbourhood dummies). This confirms many neighbourhood features carry no signal — but removing them doesn't improve predictions either. The model was already ignoring them effectively.

**Conclusion:** Linear models plateau at R² ≈ 0.86, RMSE ≈ 0.30 with the original 14 features. The remaining error could be nonlinear structure, or missing features.

### Feature Expansion — Adding Obvious Columns We Were Ignoring

Added 12 numeric features and 1 categorical:
- **Host signals:** host_is_superhost, host_identity_verified, host_has_profile_pic, host_response_rate, host_listings_count, instant_bookable
- **Review subscores:** accuracy, cleanliness, checkin, communication, location, value
- **Property type:** added as a categorical (in addition to room_type)

Feature count went from 14 → 27 raw (92 → 144 after encoding).

**Linear Regression with expanded features (val):**

| Metric | 14 features | 27 features | Delta |
|--------|-------------|-------------|-------|
| RMSE (log) | 0.3012 | 0.2878 | −4.4% |
| R² | 0.8583 | 0.8706 | +0.012 |
| MAE ($) | $61.66 | $57.05 | −$4.61 |
| Median error ($) | $25.65 | $25.13 | −$0.52 |
| Within ±15% | 43.0% | 44.8% | +1.8pp |

**Modest improvement, not a revolution.** The new features help, but not dramatically.

### Permutation Importance Analysis

Reveals what actually drives the model:

| Rank | Feature | R² drop when shuffled |
|------|---------|----------------------|
| 1 | price_per_person | +0.482 |
| 2 | accommodates | +0.262 |
| 3 | neighbourhood (Near North Side) | +0.038 |
| 4 | room_type (Entire home/apt) | +0.030 |
| 5 | neighbourhood (Loop) | +0.024 |
| 6 | neighbourhood (Lake View) | +0.023 |
| 7 | bedrooms | +0.021 |
| 8 | property_type (Private room in rental unit) | +0.019 |
| 9 | neighbourhood (Near West Side) | +0.017 |
| 10 | host_listings_count | +0.009 |

**Key insight: `price_per_person` dominates everything.** It alone accounts for R² drop of 0.48 — more than all other features combined. This makes sense: it's literally price/accommodates, which is highly correlated with the target. It may be borderline leaky (derived from the target variable).

**The new features are mostly marginal:**
- `host_listings_count` is the best new addition (+0.009)
- `review_scores_cleanliness` contributes +0.005
- `property_type` as a group contributes +0.042 — meaningful
- Everything else (superhost, identity verified, response rate, most review subscores) contributes < 0.002 each

**The real signal comes from:** property size (accommodates, bedrooms, bathrooms), location (neighbourhood), listing type (room_type, property_type), and the potentially leaky price_per_person.

### Diagnostic: Data Deep Dive (confirming/refuting model hypotheses)

#### H1: Are feature-price relationships nonlinear?

**Mostly linear, with one notable exception.** Accommodates, bedrooms, beds, bathrooms, and amenity_count all show a monotonically increasing relationship with log_price when binned into quintiles. The steps are roughly even — consistent with a linear relationship in log space.

**Exception: `number_of_reviews` is non-monotonic.** Listings with 0–1 reviews have *higher* mean log_price (5.23) than those with 7–32 reviews (5.09). This makes sense: new luxury listings haven't accumulated reviews yet. A linear model can't capture this U-shape. Similarly, `availability_rate` is mostly flat until the top quintile (>90% available), where price jumps — possibly vacant luxury units.

#### H2: Do feature interactions matter?

**Yes — room_type × accommodates is a strong interaction.**
- An Entire home/apt for 6–16 guests: mean log_price = 5.91
- A Private room for 6–16 guests: mean log_price = 4.91
- The *gap* between room types is not constant across accommodation sizes — it widens for larger properties

This is exactly the kind of interaction a linear model misses but a tree model captures naturally (it can split on room_type first, then accommodates differently within each branch).

**Neighbourhood × room_type also interacts:** In Near North Side, the gap between Entire home/apt (5.83) and Private room (5.12) is 0.71. In Lower West Side, the gap is 1.08. The premium for an entire home varies by neighbourhood — another interaction.

#### H3: Where is the model systematically wrong?

**Price-dependent bias:** The model underpredicts cheap listings (Q1 mean residual: −0.20) and overpredicts expensive ones (Q4: +0.12). This is classic regression-to-the-mean behavior in linear models — it pulls extremes toward the center.

**Heteroscedasticity:** Residual standard deviation is fairly stable across most predicted-price deciles (0.21–0.32) but jumps to **0.45 in the top decile**. The model is much less precise for expensive listings — there's more unexplained variance at the high end.

**By neighbourhood:** Woodlawn has a mean residual of +0.13 (model consistently underpredicts), while Near North Side is −0.06. Some neighbourhood-specific pricing dynamics aren't captured by the one-hot encoding alone.

#### H4: Feature quality and sparsity

**Neighbourhood sparsity is severe:**
- 76 total neighbourhoods
- 32 have fewer than 20 training listings
- 20 have fewer than 10
- 8 have fewer than 5 (Edison Park and Mount Greenwood have just 1 each)

One-hot encoding these creates features that are almost entirely zeros. Lasso correctly zeroed most of them out.

**Multicollinearity is high among size features:**
- accommodates ↔ bedrooms: r = 0.82
- accommodates ↔ beds: r = 0.87
- bedrooms ↔ beds: r = 0.82

These features are nearly interchangeable. Linear models distribute weight arbitrarily among correlated features (doesn't hurt predictions, but makes coefficients uninterpretable). Tree models are unaffected.

**Feature relevance ranking (correlation with log_price):**

| Feature | r |
|---------|---|
| accommodates | 0.58 |
| beds | 0.53 |
| bedrooms | 0.51 |
| price_per_person | 0.51 |
| bathrooms | 0.48 |
| amenity_count | 0.34 |
| review_scores_rating | 0.11 |
| availability_rate | 0.09 |
| host_age_days | 0.04 |
| review_density | 0.03 |
| number_of_reviews | −0.04 |

The bottom four features (host_age_days, review_density, number_of_reviews, availability_rate) have near-zero linear correlation with price. They may still matter in interactions or nonlinear contexts — tree models will tell us.

#### Summary: Will tree models help?

Evidence **for** (yes):
- Feature interactions exist (room_type × accommodates, neighbourhood × room_type)
- Non-monotonic relationships (number_of_reviews)
- Heteroscedasticity in top decile (trees can model different variance in different regions)
- Price-dependent bias (trees don't regress to the mean the same way)

Evidence **against** (marginal gains only):
- Most feature-price relationships are already roughly linear in log space
- The strong features (accommodates, bedrooms, bathrooms) are already well-captured
- R² of 0.86 is already high — the ceiling may not be much higher

**Prediction:** Random Forest / XGBoost will improve R² by 0.02–0.05 (to ~0.88–0.91), primarily by capturing the interactions and reducing the top-decile variance. The biggest improvement will show up in the "within ±15%" metric.

#### CORRECTION: Nonlinearity was larger than estimated

The H1 analysis above was **misleading**. It tested marginal (single-feature) relationships and found them roughly linear. But the real nonlinear structure is **multiplicative / interaction-based**, not visible in marginal plots.

The evidence: `price_per_person` (= price / accommodates) was doing massive work in the linear model. When we removed it:
- Linear regression R² dropped from 0.874 → 0.718 (−0.156)
- Random Forest recovered to 0.816 without it

The linear model needed a pre-computed ratio to approximate what is fundamentally a multiplicative relationship: `price ≈ f(accommodates) × g(room_type) × h(location)`. Linear regression can only do additive combinations, so it leaned on the cheat code. Trees learn multiplicative structure through sequential splits — no hand-engineering needed.

**The lesson:** checking individual feature-price curves for nonlinearity is insufficient. The nonlinearity lives in how features *combine*, not in the shape of any single feature's effect. A proper test would have been: fit a linear model with interaction terms and compare to one without, or directly compare linear vs. tree on the same honest feature set. We did neither until the leakage forced the question.

### Resolved: `price_per_person` Leakage

`price_per_person` = price / accommodates. Derived directly from the target variable. Its permutation importance (0.48) dwarfed every other feature — the model was partially "seeing" the answer.

**Confirmed as leakage when Random Forest exploited it:** RF achieved R² = 0.994 on validation with the feature (near-perfect — clearly reconstructing price from price/accommodates × accommodates). Removed from the pipeline.

**Impact of removal:**
- Linear regression: R² 0.874 → 0.718 (−0.156). The linear model was heavily dependent on this crutch.
- Random Forest: R² 0.994 → 0.816. Still a large drop, but RF recovers much of the gap through learned interactions.
- All prior results with `price_per_person` are inflated and should not be compared directly to post-removal results.

**Feature removed from `NUMERIC_FEATURES` in features.py.** All subsequent results are honest.

---

## Spatial Features — Plan

### What we'll add

**Feature 1: `dist_to_centre`** — Haversine distance (km) from each listing's lat/lon to Chicago Loop centroid (41.8781, −87.6298). Captures the basic urban geography: downtown listings command higher prices.

**Feature 2: `listing_density_1km`** — Count of other listings within a 1km radius. Uses sklearn's `BallTree` with haversine metric. Captures market saturation: a listing in a dense tourist area may price differently than an isolated one. High density could mean either (a) desirable area → higher prices, or (b) more competition → lower prices. The model will figure out which.

**Feature 3: `mean_price_1km`** — Mean log_price of neighbouring listings within 1km. This is a spatial lag — "what do nearby listings charge?" Strong theoretical basis in hedonic pricing: location value is partly revealed by neighbours' prices. **Must be computed on training set only** to avoid leakage — val/test listings look up training neighbours' prices, never their own split's.

**Why these three:**
- `dist_to_centre` replaces the coarse 76-neighbourhood one-hot with a single continuous gradient. One number instead of 76 sparse columns.
- `listing_density_1km` captures something neighbourhoods can't: micro-location effects. Two listings in "Near North Side" could be in very different micro-markets.
- `mean_price_1km` is the spatial equivalent of "comparable sales" in real estate appraisal. It directly encodes "what is this location worth?" from the data.

**What we won't add yet:**
- POI density (restaurants, transit stops via osmnx) — requires external API, adds complexity, unclear if the marginal signal justifies it given our dataset size.

### Spatial Features — Results

**Linear Regression with spatial features (val):**

| Metric | No spatial | + spatial | Delta |
|--------|-----------|-----------|-------|
| RMSE (log) | 0.2878 | 0.2847 | −1.1% |
| R² | 0.8706 | 0.8734 | +0.003 |
| MAE ($) | $57.05 | $56.41 | −$0.64 |
| Median error ($) | $25.13 | $25.10 | −$0.03 |
| Within ±15% | 44.8% | 44.9% | +0.1pp |

**Modest overall improvement in the linear model.** But the permutation importance tells a more interesting story:

| Feature | R² drop |
|---------|---------|
| dist_to_centre | +0.062 |
| mean_price_1km | +0.007 |
| listing_density_1km | +0.001 |
| neighbourhood (all 76 dummies combined) | +0.027 |

**`dist_to_centre` alone is 2.3x more important than all 76 neighbourhood dummies combined.** One continuous feature encodes location better than 76 sparse binary columns. This strongly suggests we could drop neighbourhood_cleansed from the categorical features and rely on spatial features instead — fewer features, more signal.

`listing_density_1km` is nearly useless in the linear model. It may carry nonlinear signal (density interacting with room_type or property quality) that tree models can capture.

`mean_price_1km` adds moderate signal — the spatial lag ("what do neighbours charge?") provides information beyond just distance to downtown.

### Spatial Features — Detailed Ablation

Tested adding lat/lon, distance × room_type interactions, and dropping neighbourhood dummies:

| Variant | Features | RMSE (log) | R² | Median err ($) | Within ±15% |
|---------|----------|-----------|-----|---------------|-------------|
| A: Spatial only | 147 | 0.2847 | 0.8734 | $25.10 | 44.9% |
| B: + lat/lon | 149 | 0.2851 | 0.8731 | $25.58 | 44.9% |
| C: + lat/lon + interactions | 153 | 0.2849 | 0.8732 | $25.33 | 44.6% |
| **D: C but drop neighbourhood** | **77** | **0.2838** | **0.8742** | **$24.02** | **46.6%** |

**Key finding: Dropping the 76 neighbourhood dummies *improves* the model.**

Variant D is the best model so far:
- R² 0.8742 (best yet)
- Within ±15% jumps to 46.6% (best yet, up from 44.9%)
- Median dollar error drops to $24.02
- Uses **half the features** (77 vs 147–153)

**Why this works:** The neighbourhood dummies were adding noise. 32 of 76 neighbourhoods had < 20 listings — those columns were mostly zeros, contributing nothing but variance. The continuous spatial features (dist_to_centre, lat, lon, mean_price_1km, listing_density_1km) encode the same location information more efficiently and with less noise.

**The lat/lon and interactions didn't help on their own** (variants B and C are flat vs A). But when you remove the neighbourhood noise they were competing with, the spatial features do their job better.

**Implication:** Neighbourhood identity doesn't matter for price prediction beyond what geography already tells you. "Near North Side" is expensive because it's close to downtown and near the lake — not because of the label. The spatial features capture the *why* behind neighbourhood pricing.

### Steps 6–7 — Tree Models (honest, no price_per_person)

All results below use 76 features (no `price_per_person`, no neighbourhood dummies).

**RF Hyperparameter search (48 combos, 5-fold CV):**
- Best: n=500, depth=20, min_leaf=1 → CV RMSE = 0.3513
- Tuning barely mattered — defaults (n=100, depth=None, min_leaf=1) gave 0.3549
- Key finding: `min_samples_leaf` is the most impactful RF param; model wants deep leaves
- `max_depth` ≥ 20 is equivalent to unlimited; depth=10 hurts

**XGBoost Hyperparameter search (18 combos, 5-fold CV):**
- Best: lr=0.1, depth=7, n_est=300 → CV RMSE = 0.3404
- Higher learning rates (0.2) start to overfit
- Depth 7 consistently beats 3 and 5

**Final comparison (validation set, honest features):**

| Model | RMSE (log) | R² | MAE ($) | Median err ($) | Within ±15% | Train R² |
|-------|-----------|-----|---------|---------------|-------------|----------|
| Linear Regression | 0.4247 | 0.718 | $77.19 | $34.45 | 36.7% | — |
| Random Forest (tuned) | 0.3422 | 0.817 | $59.42 | $25.44 | 46.7% | 0.974 |
| XGBoost (tuned) | 0.3312 | 0.829 | $59.90 | $23.04 | 47.9% | 0.992 |

**Deltas from Linear → XGBoost:**
- RMSE: 0.425 → 0.331 (−22%)
- R²: 0.718 → 0.829 (+0.111)
- Within ±15%: 36.7% → 47.9% (+11.2pp)
- Median error: $34.45 → $23.04 (−33%)

**Tree models deliver a real, meaningful improvement.** The nonlinear structure (interactions, multiplicative relationships) accounts for ~11 percentage points of R². This validates the corrected H1 analysis — the nonlinearity is in feature combinations, not individual feature shapes.

**Overfitting remains a concern.** Both tree models show large train/val gaps (RF: 0.974 vs 0.817, XGBoost: 0.992 vs 0.829). The models are memorising training data more than we'd like. XGBoost's regularisation helps slightly on val but doesn't prevent the gap. With ~5,300 training rows, there may not be enough data for deep trees to generalise fully.

**XGBoost is the best model so far,** but the margin over RF is small (R² 0.829 vs 0.817). The real jump was linear → tree, not RF → XGBoost.

### Benchmarking Against Published Work

Our results compared to typical published Airbnb price prediction (log price):

| Model | Our R² | Published range | Position |
|-------|--------|----------------|----------|
| Linear Regression | 0.718 | 0.55–0.72 | Upper end |
| Random Forest | 0.817 | 0.65–0.82 | Upper end |
| XGBoost | 0.829 | 0.70–0.85 | Above average |

Reference points: Kalehbasti et al. (2019, SF, ~7K rows) got XGBoost R² ~0.74. Most Kaggle NYC notebooks land 0.50–0.65. Studies adding NLP push to ~0.75–0.78.

Our strong results likely come from: good feature engineering (spatial features, host signals, review subscores), the $5K price cap removing erroneous data, and possibly lower price variance in Chicago vs NYC/SF.

Traditional housing datasets (Ames, King County) achieve R² 0.87–0.93 — but those are fundamentally easier tasks (actual sale prices, not host-set listing prices). Airbnb pricing is inherently noisier due to subjective host pricing, photo/description quality, and seasonality.

**Conclusion:** R² = 0.83 is a strong result. Further gains would likely require NLP features, external data (POI, transit), or image features — not more hyperparameter tuning.

### Step 9 — NLP Features (Ablation Study)

**NLP features extracted from listing `description` field (98% non-null, avg 395 chars):**
- 10 LDA topic weights (fit on training descriptions only)
- 3 VADER sentiment scores (compound, positive, negative)
- Total: 13 NLP features concatenated horizontally with 76 structured features → 89 features

**Ablation result (XGBoost, validation set):**

| Features | RMSE (log) | R² | MAE ($) | Median err ($) | Within ±15% |
|----------|-----------|-----|---------|---------------|-------------|
| Structured only (76) | 0.3312 | 0.8286 | $59.90 | $23.04 | 47.9% |
| Structured + NLP (89) | 0.3280 | 0.8319 | $58.07 | $24.31 | 48.5% |
| **Delta** | **−0.003** | **+0.003** | **−$1.83** | **+$1.27** | **+0.6pp** |

**NLP adds almost nothing.** ΔR² = +0.003, ΔRMSE = −0.003. The improvement is within noise.

**Why:** The structured features already capture what the text describes. A listing that mentions "spacious" and "modern" is also the one with 3 bedrooms and 2 bathrooms in a good neighbourhood — information the model already has from the tabular features. The text is redundant, not complementary.

**LDA topics found (interpretable but not predictive):**
- Topic 0: spacious | condo | modern | space | north
- Topic 4: walking | distance | park | guests | house
- Topic 5: parking | street | free | quiet | chicago
- Topic 6: bed | room | queen | private | kitchen
- Topic 9: min | walk | field | line | wrigley (Wrigleyville area)

These are sensible clusters, but they correlate with room_type, property_type, and location — features the model already uses.

**This is a real result.** The brief says: "if it doesn't improve anything, document that result — it is still a real result." NLP on listing descriptions does not meaningfully improve Airbnb price prediction when strong structured + spatial features are present. This aligns with the literature — studies that show large NLP gains typically have weaker structured feature sets.

### NLP Deep Dive — Exhaustive Exploration

Baseline for all comparisons: XGBoost structured-only R² = 0.8286.

#### A. TF-IDF Variants (raw TF-IDF features, not reduced to topics)

| Variant | R² | RMSE | Within ±15% |
|---------|-----|------|-------------|
| TF-IDF desc, max=50 | 0.8297 | 0.3301 | 46.6% |
| TF-IDF desc, max=200 | 0.8282 | 0.3316 | 46.3% |
| TF-IDF desc, max=500 | 0.8261 | 0.3336 | 45.5% |
| **TF-IDF name, max=50** | **0.8377** | **0.3223** | **45.8%** |
| TF-IDF desc+name, max=200 | 0.8246 | 0.3350 | 45.1% |
| TF-IDF desc bigrams, max=200 | 0.8293 | 0.3306 | 45.2% |

**Surprise: listing name TF-IDF (50 features) is the best NLP result at R² = 0.8377 (+0.009).** This beats every description-based approach. The short listing title ("3BR/2BR Walk to North Ave Beach") packs more price-relevant signal per token than the verbose description. It captures bedroom counts, neighbourhood names, and amenity keywords in a concise, structured way that TF-IDF can extract efficiently.

More description TF-IDF features actively hurt — max=500 is worse than max=50. The description is too noisy for bag-of-words to extract signal from.

#### B. Keyword Features

| Variant | R² | RMSE | Within ±15% |
|---------|-----|------|-------------|
| 27 binary keywords | 0.8330 | 0.3270 | 47.5% |

Best individual keyword correlations with log_price:
- "view" (r=+0.241) — strongest text signal, 17% of listings
- "rooftop" (r=+0.177) — luxury marker
- "penthouse" (r=+0.169) — luxury marker
- "modern" (r=+0.146) — quality signal
- "luxury" (r=+0.128) — direct price signal
- "cozy" (r=−0.085) — associated with smaller/cheaper listings
- "downtown" (r=−0.095) — surprisingly negative (may proxy for small studios)

Keywords marginally outperform TF-IDF and LDA — hand-picked features beat unsupervised extraction.

#### C. Sentiment Analysis

**Sentiment by price quartile (training set):**

| Quartile | Mean compound | Median compound |
|----------|--------------|----------------|
| Q1 (cheap) | 0.750 | 0.877 |
| Q2 | 0.784 | 0.906 |
| Q3 | 0.836 | 0.931 |
| Q4 (expensive) | 0.831 | 0.931 |

Expensive listings have slightly more positive descriptions, but the effect is weak and plateaus at Q3.

**Sentiment correlations with log_price:**

| Text field | r |
|-----------|---|
| neighborhood_overview | +0.160 |
| host_about | +0.132 |
| description | +0.130 |
| name | +0.024 |

`neighborhood_overview` has the strongest sentiment-price correlation — hosts in nice areas write more positively about their neighbourhood.

**Critical finding: sentiment is NOT redundant with review scores.** Correlation between description sentiment and review_scores_rating is only r = +0.006. They measure completely different things — description sentiment reflects host marketing tone, review scores reflect guest experience.

**Description length does NOT predict price.** Word count correlation with log_price: r = +0.043. Mean word count is ~60–65 across all quartiles.

**Sentiment ablation (each field added to XGBoost):**

| Feature added | R² | Within ±15% |
|--------------|-----|-------------|
| + description sentiment | 0.8276 | 44.6% |
| + name sentiment | 0.8248 | 47.7% |
| + neighborhood_overview sentiment | 0.8318 | 47.2% |
| + host_about sentiment | 0.8339 | 48.3% |
| + all sentiments (12 feats) | 0.8334 | 49.0% |
| + desc word count only | 0.8314 | 48.0% |

`host_about` sentiment is the best single sentiment feature (+0.005 R²). All sentiments combined gives best within-±15% (49.0%) but R² is flat.

#### D. Length / Readability / Name Features

| Variant | R² | RMSE | Within ±15% |
|---------|-----|------|-------------|
| 6 length/readability features | 0.8293 | 0.3306 | 47.2% |
| 9 name features | 0.8263 | 0.3334 | 46.2% |

Neither helps meaningfully.

#### E. Fusion Strategies (how to combine NLP + structured)

| Method | R² | RMSE | Within ±15% |
|--------|-----|------|-------------|
| Horizontal concatenation | 0.8319 | 0.3280 | 48.5% |
| Stacking (Ridge meta) | 0.8290 | 0.3309 | 48.2% |
| Residual modeling | 0.8269 | 0.3329 | 47.5% |
| Weighted avg (0.95/0.05) | 0.8272 | 0.3326 | 47.0% |
| Weighted avg (0.9/0.1) | 0.8226 | 0.3370 | 45.4% |

**NLP-only model: R² = 0.189.** Text alone is nearly useless for price prediction — it explains only 19% of variance.

**Horizontal concatenation is the best fusion method**, confirming our original choice. Stacking and residual modeling perform slightly worse — likely because the NLP signal is too weak for a meta-learner to exploit. Weighted averaging actively hurts as NLP weight increases.

#### NLP Summary

| Approach | Best R² | Δ from baseline |
|----------|---------|-----------------|
| Structured only (baseline) | 0.8286 | — |
| + LDA topics + sentiment | 0.8319 | +0.003 |
| + keywords (27) | 0.8330 | +0.004 |
| + all sentiments (12) | 0.8334 | +0.005 |
| + host_about sentiment alone | 0.8339 | +0.005 |

**No NLP approach improves R² by more than 0.005.** The text in Airbnb listings is redundant with the structured features. Listings that say "spacious modern condo with lake view" are the ones with 3 bedrooms, high amenity count, and Near North Side location — information the model already has.

**The one interesting finding:** `host_about` sentiment (not description, not reviews) is the single best text feature. This may reflect host professionalism/effort as a subtle quality signal that isn't captured by any structured feature. But at +0.005 R², it's not worth the pipeline complexity.

### Advanced ML Techniques

#### Optuna Bayesian HPO (100 trials, 9 XGBoost hyperparameters)

Best params: lr=0.058, depth=9, n_est=469, min_child_weight=10, subsample=0.79, colsample=0.76, reg_lambda=4.4

| Model | R² | RMSE | Within ±15% |
|-------|-----|------|-------------|
| XGBoost (manual tuning) | 0.8286 | 0.3312 | 47.9% |
| XGBoost (Optuna 100 trials) | 0.8363 | 0.3237 | 47.2% |

+0.008 R² from Bayesian HPO. Key insight: Optuna found that `min_child_weight=10` and `subsample=0.79` help — both regularize by preventing the model from fitting to individual listings.

#### Feature Engineering Experiments

| Variant | R² | RMSE | Within ±15% |
|---------|-----|------|-------------|
| Polynomial interactions (2,926 feats) | 0.8211 | 0.3384 | 45.9% |
| Target-encoded neighbourhood | 0.8288 | 0.3310 | 46.6% |
| Baseline (76 feats) | 0.8286 | 0.3312 | 47.9% |

Polynomial interactions **hurt** — too many noisy terms. Target-encoded neighbourhood is flat — spatial features already capture everything. Feature engineering has been exhausted.

#### Diverse Model Stacking ("The Soup")

**Layer 1 — 7 diverse base models (validation R²):**

| Model | R² | Notes |
|-------|-----|-------|
| CatBoost | 0.8330 | Best individual non-XGBoost model |
| XGBoost | 0.8286 | Our previous best |
| GradientBoosting | 0.8208 | |
| Random Forest | 0.8171 | |
| KNN (k=10) | 0.7602 | |
| Ridge | 0.7181 | |
| ElasticNet | 0.7066 | |

**Layer 2 — meta-learners on OOF predictions:**

| Meta-learner | R² | RMSE | Within ±15% |
|-------------|-----|------|-------------|
| **Meta-XGB (predictions only)** | **0.8432** | **0.3168** | **47.7%** |
| Meta-Ridge (predictions + features) | 0.8428 | 0.3172 | 49.1% |
| Meta-Ridge (predictions only) | 0.8401 | 0.3200 | 48.0% |
| Meta-XGB (predictions + features) | 0.8409 | 0.3191 | 48.1% |
| Simple average (all 7) | 0.8205 | 0.3390 | 43.6% |
| Inverse-RMSE weighted average | 0.8239 | 0.3357 | 44.4% |

**R² = 0.8432 is our new best.** The meta-XGB on base model predictions beats every individual model.

Meta-Ridge weights reveal what the stack values: CatBoost (0.43) and XGBoost (0.32) dominate. ElasticNet gets negative weight (−0.16) — the meta-learner uses it as a *correction* signal, not a prediction.

Simple averaging hurts — the weak models (Ridge, ElasticNet, KNN) drag down the strong ones. A learned meta-learner is essential.

**The full regression journey:**

| Step | Model | R² | Within ±15% |
|------|-------|-----|-------------|
| 0 | Mean baseline | −0.001 | 14.6% |
| 1 | Linear regression (14 feats) | 0.718 | 36.7% |
| 6 | Random Forest | 0.817 | 46.7% |
| 7 | XGBoost (manual) | 0.829 | 47.9% |
| 7b | XGBoost (Optuna) | 0.836 | 47.2% |
| 10 | **Stacked ensemble (7 models → XGB meta)** | **0.843** | **47.7%** |

### Two-Snapshot Experiment (March + June 2025)

Downloaded Chicago March 2025 snapshot (8,748 rows). Overlap analysis:
- 7,513 listings appear in both snapshots
- 1,235 March-only, 1,091 June-only (2,326 unique new listings)
- 90% of overlapping listings changed price; 67.5% increased (seasonal)
- Median price change: +$19 (+16.4%)

**Option B — Combined data, random split:**

| Metric | June only (5.3K train) | Combined (10.7K train) | Delta |
|--------|----------------------|----------------------|-------|
| R² | 0.8363 | 0.8523 | **+0.016** |
| RMSE | 0.3237 | 0.2895 | −10.6% |
| Within ±15% | 47.2% | 48.1% | +0.9pp |
| Median err ($) | $23.43 | $21.47 | −$1.96 |
| Train R² | 0.992 | 0.984 | gap shrank |

**Doubling the data pushed R² from 0.836 → 0.852.** The learning curve prediction was correct — more data helps. Overfitting gap shrank from 0.156 → 0.132.

**Caveat: Listing identity leakage.** Random split means the same listing (March + June versions) can appear in train and val. We tested this with an ID-based split:

| Split method | R² | Median err ($) |
|-------------|-----|---------------|
| Row-split (leaky) | 0.852 | $21.47 |
| ID-split (honest) | 0.798 | $26.88 |
| **Leakage effect** | **+0.054** | **−$5.41** |

**The leakage inflated R² by 0.054** — more than all our model improvements combined. When the model has never seen any version of a listing, it drops to R² = 0.80. The row-split was flattering because the model recognised listings it had seen 3 months earlier at a slightly different price.

The honest combined-data R² (0.80) is actually *worse* than June-only (0.836). Adding March data introduces temporal noise — different prices for the same features — that confuses the model when it can't cheat via listing identity. **More data from the same city at different times doesn't help if you split honestly.** The extra rows are mostly the same listings, not new information.

**Option C — Temporal split (train March → predict June):**

| Metric | Value |
|--------|-------|
| R² | 0.7343 |
| RMSE | 0.4128 |
| Within ±15% | 35.3% |
| Median err ($) | $33.45 |

**The model is NOT temporally robust.** A 3-month gap drops R² by 0.10. March→June sees a systematic seasonal price increase (+16% median) that the model can't anticipate from March-only training. This validates the brief's "known limitation" about static snapshots and is an important honest result.

### Learning Curve Analysis

| Training % | n_train | Train R² | Val R² | Gap |
|-----------|---------|---------|--------|-----|
| 10% | 533 | 0.996 | 0.749 | 0.247 |
| 30% | 1,600 | 0.995 | 0.776 | 0.219 |
| 50% | 2,667 | 0.994 | 0.796 | 0.198 |
| 70% | 3,733 | 0.994 | 0.824 | 0.170 |
| 90% | 4,800 | 0.992 | 0.835 | 0.158 |
| 100% | 5,334 | 0.992 | 0.836 | 0.156 |

Val R² is still climbing at 100% — the model is data-starved, not model-limited. The two-snapshot experiment confirmed this: doubling data to 10.7K rows gave +0.016 R².

### Multi-Seed Validation (5 seeds)

| Seed | XGBoost R² | Stack R² |
|------|-----------|---------|
| 42 | 0.836 | 0.843 |
| 123 | 0.855 | 0.849 |
| 456 | 0.851 | 0.847 |
| 789 | 0.850 | 0.841 |
| 2024 | 0.819 | 0.813 |

**XGBoost (Optuna):**
- Median R² = **0.850**, Mean = 0.842, Std = 0.013
- Range: [0.819, 0.855]

**Stacked Ensemble:**
- Median R² = **0.843**, Mean = 0.839, Std = 0.013
- Range: [0.813, 0.849]

**Key findings:**

1. **The stack does NOT consistently beat XGBoost.** XGBoost wins on 4 of 5 seeds (median 0.850 vs 0.843). Our original seed 42 was the one case where stacking helped — a lucky split. The stacking overhead (7 models × 5-fold OOF) is not justified.

2. **Variance across seeds is ±0.013 R².** This means our reported R² has an uncertainty of about ±1.3 percentage points. The difference between any two model variants less than ~0.02 apart is indistinguishable from split noise.

3. **Seed 2024 is an outlier** (R² = 0.819 for both models). Some val splits are just harder — likely more unusual listings landed in val. This is why multi-seed reporting matters.

4. **The honest, robust R² for our best model is ~0.84–0.85** (median across seeds), not the 0.843 from a single seed. This is still strong relative to published Airbnb work.

### Individual Amenity Parsing

Parsed the amenities JSON column (2,421 unique amenities) into binary features instead of just counting.

**Strongest amenity correlations with log_price:**

| Amenity | r | Interpretation |
|---------|---|---------------|
| lock on bedroom door | −0.49 | Shared accommodation marker |
| elevator | +0.39 | Modern high-rise/downtown |
| dishwasher | +0.35 | Quality signal |
| gym | +0.33 | Building amenity = higher tier |
| free street parking | −0.20 | Suburban/residential |
| pool | +0.24 | Luxury marker |
| city skyline view | +0.23 | Premium location |

**Ablation (XGBoost Optuna params, validation):**

| Features | R² | Within ±15% |
|----------|-----|-------------|
| Baseline (76 structured) | 0.8364 | 46.8% |
| + 31 individual amenities | 0.8384 | 46.7% |
| + top 10 positive | 0.8388 | 48.6% |
| + top 10 pos + top 4 neg | 0.8397 | 47.9% |

**+0.003 R².** Amenities have strong individual correlations but XGBoost already captures most of their signal through correlated features (amenity_count, property_type, location). The hedonic coefficients are valuable for interpretability (SHAP) even if they don't move R² much.

### Regression — Final Conclusion

**Updated benchmarking (from literature search with live web sources):**

Top *published peer-reviewed* Airbnb pricing results:
- Random Forest R² = 0.726 (Seattle, 2025)
- Neural networks R² = 0.769
- XGBoost + LDA topics R² ≈ 0.70

**Our median R² = 0.85 across seeds is significantly above the published frontier** by 0.07–0.15 points. This gap comes from:
1. Careful outlier treatment ($5K cap, removing 51 garbage listings)
2. Strong spatial features (dist_to_centre beats 76 neighbourhood dummies)
3. Removing leaky features (price_per_person)
4. Optuna-tuned XGBoost with regularisation

**What we tried that didn't help (< ±0.013 seed noise):**
- Regularised linear models (Ridge, Lasso, ElasticNet)
- NLP features (TF-IDF, LDA, sentiment, keywords — exhaustively tested)
- Polynomial interaction features
- Target-encoded neighbourhoods
- Individual amenity parsing
- Two-snapshot combined training (leakage-inflated)

**What genuinely helped:**
- Outlier trimming: +0.14 R²
- Tree models over linear: +0.10 R²
- Spatial features replacing neighbourhood dummies: +0.01 R² (but halved feature count)
- Optuna HPO: +0.008 R²
- More data (combined snapshots, honest eval): data-limited, not model-limited

**R² > 0.90 is not achievable on Airbnb data** without image features, external POI/transit data, or data leakage. The irreducible noise from subjective host pricing, photo quality, and seasonality sets a hard ceiling. Our R² ≈ 0.85 represents a strong result that exceeds published work.

### Literature Search: Advanced Techniques (what else exists)

Searched for techniques beyond standard XGBoost/RF that could push Airbnb pricing further.

**What exists in published work:**
- **GWR/MGWR** (geographically weighted regression) — lets coefficients vary by location. GNNWR improved MAE by 13.5% over GWR in a Shenzhen housing study. More interpretable than ML but lower predictive power.
- **Graph Neural Networks** on spatial proximity graphs — 2–5% RMSE improvement over non-graph baselines in housing. Conceptually elegant but heavy to implement.
- **Image features** (CNN on listing photos) — multimodal Amsterdam study achieved MAPE 5.57% combining tabular + BERT + MobileNet. 3–8% RMSE improvement reported. This is the most promising avenue but out of scope for classical ML.
- **Aspect-based sentiment analysis** on reviews — extracts per-aspect sentiment (cleanliness, location, value). Transformer ABSA achieves F1 90.6%. Negative reviews have 2x price impact of positive reviews.
- **External data** — Walk Score, transit proximity, POI density. Crime data shows ~13% rent premium in safe vs average areas. Walkability premium declined post-COVID.
- **Individual amenity parsing** — pool, parking, gym have distinct hedonic coefficients. Additional bedroom ≈ +29% ADR. We tested this (+0.003 R²).

**What achieves R² > 0.90 on Airbnb data:** Almost nothing in peer-reviewed work. Top published results are R² 0.73–0.77. Claims of R² > 0.90 typically involve spatial lag leakage, image features, or near-proxy features (revenue, occupancy). Our R² ≈ 0.85 already exceeds the published frontier significantly.

**What we decided not to implement (and why):**
- GNN/deep tabular (TabNet, SAINT): rarely beat XGBoost by >1–2 R² on tabular data
- Image features: requires downloading photos, CNN infrastructure — out of scope
- External POI data: requires osmnx/API calls, marginal expected gain given our spatial features
- Spatial lag of price refinement: we already have `mean_price_1km`; KNN variant might add +0.01 but within seed noise

### Regression — Final Summary

**Best single model:** XGBoost (Optuna-tuned), median R² = **0.850** across 5 seeds
**Best ensemble:** 7-model stack → XGB meta, R² = 0.843 on seed 42 (but does NOT consistently beat single XGBoost across seeds)
**Recommended model for production:** Optuna XGBoost (simpler, more robust, faster)

**The full journey from baseline to final:**

| Step | What changed | R² | Δ | Key insight |
|------|-------------|-----|---|------------|
| 0 | Mean baseline | −0.001 | — | Floor |
| 1 | Linear regression | 0.716 | +0.717 | Features work |
| — | $5K price cap | 0.858 | +0.142 | Data cleaning > modeling |
| — | Dropped price_per_person | 0.718 | −0.140 | Leakage caught |
| — | Spatial features, drop neighbourhood | 0.718 | 0 | Cleaner features, same R² |
| 6 | Random Forest | 0.817 | +0.099 | Nonlinearity is real |
| 7 | XGBoost | 0.829 | +0.012 | Marginal over RF |
| 7b | XGBoost (Optuna) | 0.836 | +0.007 | HPO helps modestly |
| 9 | + NLP features | 0.832 | −0.004 | NLP is redundant |
| — | + Individual amenities | 0.840 | +0.004 | Marginal |
| — | Stacked ensemble | 0.843 | +0.003 | Not robust across seeds |
| **Final** | **XGBoost (Optuna), 5-seed median** | **0.850** | — | **Honest number** |

---

## Classification

### Target Selection

Three candidate targets for "investment grade" classification:

| Target | Definition | Source |
|--------|-----------|--------|
| IA Revenue | Top 25% of Inside Airbnb's `estimated_revenue_l365d` | Pre-computed by IA |
| Proxy Revenue | Top 25% of `price × (30 - availability_30)` | Brief's formula |
| Occupancy | Top 25% of `estimated_occupancy_l365d` (≥162 days/year) | Occupancy only |

**Target correlations (training set):**

| | IA Revenue | Proxy Revenue | Occupancy |
|--|-----------|--------------|-----------|
| IA Revenue | 1.00 | 0.24 | 0.57 |
| Proxy Revenue | 0.24 | 1.00 | −0.04 |
| Occupancy | 0.57 | −0.04 | 1.00 |

Only 5.7% of listings are positive in all three. Proxy Revenue and Occupancy are essentially uncorrelated (r = −0.04) — they measure completely different things.

### Leakage Analysis

**Critical finding:** initial results showed AUC 0.95–0.97 across all targets. Investigation revealed feature leakage:

- **Occupancy target:** `number_of_reviews` (AUC drop = 0.29) and `review_density` (0.15) dominated. Reviews are a *consequence* of occupancy, not a cause — tautological.
- **Proxy Revenue target:** `availability_rate` is literally part of the target formula.
- **IA Revenue:** inherits review leakage.

**Impact of removing leaky features (occupancy target):**

| Features | AUC | F1 |
|----------|-----|-----|
| All features | 0.970 | 0.832 |
| No review features | 0.845 | 0.600 |
| No reviews, no availability | 0.839 | 0.595 |
| Property + host + spatial only | 0.839 | 0.595 |

**Reviews were responsible for 0.13 AUC.** The honest occupancy AUC is 0.84, not 0.97.

### Clean Feature Comparison Across Targets

Using only property + host + spatial features (no reviews, no availability):

| Target | XGBoost AUC | XGBoost F1 |
|--------|------------|-----------|
| **Proxy Revenue** | **0.939** | **0.769** |
| IA Revenue | 0.917 | 0.680 |
| Occupancy | 0.839 | 0.595 |

### Deep Analysis: Proxy Revenue (chosen target)

**Why Proxy Revenue:**
1. Strongest AUC (0.939) and F1 (0.769) with clean features
2. Best calibration — predicted probabilities are meaningful (Brier score 0.079)
3. Transparent formula, no opaque pre-computation
4. No feature leakage with clean feature set
5. Actionable threshold analysis for investor/host framing

**Metrics:**
- ROC-AUC: 0.939
- PR-AUC: 0.855 (more informative under class imbalance)
- Brier score: 0.079 (well-calibrated)

**Calibration (predicted vs actual positive rate):**

| Predicted | Actual |
|-----------|--------|
| 1% | 5% |
| 15% | 17% |
| 25% | 26% |
| 55% | 38% |
| 97% | 94% |

Reasonably well-calibrated, especially at the tails. Some wobble in the middle.

**Threshold analysis (precision-recall tradeoff):**

| Threshold | Precision | Recall | F1 | n flagged |
|-----------|----------|--------|-----|-----------|
| 0.2 | 0.709 | 0.832 | 0.766 | 320 |
| 0.4 | 0.802 | 0.773 | 0.787 | 263 |
| 0.5 | 0.827 | 0.718 | 0.769 | 237 |
| 0.7 | 0.851 | 0.648 | 0.736 | 208 |
| 0.9 | 0.938 | 0.495 | 0.647 | 144 |

**Investor framing (precision targets):**

| Precision target | Threshold | Recall | Listings flagged |
|-----------------|-----------|--------|-----------------|
| ≥80% | 0.38 | 78.0% | 266 |
| ≥85% | 0.68 | 67.0% | 214 |
| ≥90% | 0.84 | 54.9% | 166 |
| ≥95% | 0.92 | 44.7% | 128 |

At 90% precision, the model flags 166 listings and 149 are genuinely investment-grade. An investor reviewing these would waste time on only 17 false positives while capturing 55% of all opportunities.

### Classification Complexity Ladder (clean features, formal run)

| Step | Model | ROC-AUC | PR-AUC | F1 | Precision | Recall |
|------|-------|---------|--------|-----|----------|--------|
| 0 | Majority baseline | 0.500 | 0.239 | 0.386 | 0.239 | 1.000 |
| 1 | Logistic Regression | 0.918 | 0.807 | 0.739 | 0.834 | 0.663 |
| 2 | LogReg (balanced) | 0.919 | 0.806 | 0.684 | 0.602 | 0.791 |
| 3 | Random Forest | 0.943 | 0.858 | 0.757 | 0.839 | 0.689 |
| 4 | XGBoost | 0.939 | 0.855 | 0.769 | 0.827 | 0.718 |
| 5 | XGBoost (threshold=0.37) | 0.939 | 0.855 | **0.794** | 0.797 | 0.791 |

### Statistical Deep Dive

#### RF vs XGBoost: Dead heat (5-seed validation)

| | RF | XGBoost |
|--|-----|---------|
| Median AUC | 0.936 | 0.931 |
| Mean AUC | 0.933 | 0.933 |
| Std | 0.010 | 0.009 |
| Wins | 3/5 | 2/5 |

Mean difference: **+0.0002 AUC** (RF − XGB). Statistically indistinguishable. RF's edge on seed 42 was split noise.

#### Balanced vs Unbalanced LogReg: Balanced destroys calibration

AUC identical (0.918 vs 0.919) — `class_weight='balanced'` changes probabilities, not rankings.

| Model | Predicted | Actual | Gap |
|-------|----------|--------|-----|
| Unbalanced | 0.49 | 0.40 | −0.09 |
| Balanced | 0.49 | 0.20 | **−0.29** |
| Balanced | 0.70 | 0.35 | **−0.36** |

Balanced inflates all probabilities ~2x. At optimal thresholds, F1 is identical (0.743 vs 0.742). **Conclusion:** `class_weight='balanced'` is harmful here — miscalibrated probabilities with no F1 gain. Threshold tuning on unbalanced model is strictly better.

#### Linear → Tree Gap: Small but real, driven by interactions

93.5% agreement. On 74 disagreements, XGBoost correct 57%, LogReg 43%.

**XGBoost says yes, LogReg says no** (47 cases, 51% positive): Expensive ($285), superhost, closer to downtown. LogReg sees high price and predicts low occupancy. XGBoost captures interaction: expensive + superhost + good location = high revenue.

**LogReg says yes, XGBoost says no** (27 cases, 33% positive): Very expensive ($338), professional hosts (23 listings). XGBoost correctly identifies overpriced property manager listings that don't book well.

Key nonlinear features only XGBoost uses: `listing_density_1km` (AUC drop +0.008 vs −0.0001 for LogReg), `minimum_nights` (+0.006 vs +0.0003).

#### Target Decomposition: How much is just price prediction?

| Target | AUC | What it measures |
|--------|-----|-----------------|
| High price only (top quartile) | **0.958** | Can we predict expensive listings? |
| Low availability only (high bookedness) | 0.852 | Can we predict popular listings? |
| Proxy revenue (price × bookedness) | 0.939 | Our actual target |

**63% of investment-grade listings are simply the expensive ones.** Raw price alone achieves AUC 0.90 as a classifier — no model needed. The classification is largely re-solving the regression problem.

The proxy revenue target is dominated by the price component, which is easy to predict from property attributes (we already proved this at R² = 0.85 in regression). The availability/bookedness component adds noise that *lowers* AUC from 0.958 to 0.939. The model adds genuine value only for the 37% of investment-grade listings that are moderately priced but highly booked.

**Comparison to published work:** Most Airbnb classification papers report AUC 0.71–0.83 on harder targets (5-star ratings, booking cancellations, occupancy). Hotel occupancy classification reaches AUC ~0.94 with richer data. Our AUC 0.93 is real and not leaking, but the target definition makes the task inherently easier than published benchmarks.

**Honest framing:** The classification model is most useful when combined with regression — regression tells you *what a listing should cost*, classification tells you *which listings are positioned for high revenue*. The 37% of investment-grade listings that aren't simply expensive are the ones where the classification adds value over raw price ranking.

#### Spatial leakage check

`mean_price_1km` correlates with investment grade at r = +0.40, but removing it *improves* AUC (0.939 → 0.946). The correlation comes from price correlation, not leakage. No spatial leakage detected.

#### Bootstrap Threshold Analysis (1000 iterations)

| Stat | Optimal threshold | F1 at optimal |
|------|------------------|---------------|
| Mean | 0.375 | 0.794 |
| Std | 0.040 | 0.019 |
| 95% CI | [0.30, 0.53] | [0.757, 0.831] |

The threshold is **robust** — not overfit to this val set. The F1 peak is flat: any threshold in 0.30–0.45 gives F1 between 0.780 and 0.787. The model is forgiving around the operating point.

| Threshold | F1 | Precision | Recall |
|-----------|-----|----------|--------|
| 0.20 | 0.766 | 0.709 | 0.832 |
| 0.30 | 0.780 | 0.762 | 0.799 |
| 0.35 | 0.787 | 0.783 | 0.791 |
| 0.40 | 0.787 | 0.802 | 0.773 |
| 0.50 | 0.769 | 0.827 | 0.718 |

Moving from 0.30 → 0.50 trades recall (0.80 → 0.72) for precision (0.76 → 0.83). The webapp threshold slider should let users choose their tradeoff.

**Profile: What makes a listing investment-grade (occupancy-based analysis):**

| Feature | IG median | Non-IG median | Ratio |
|---------|----------|--------------|-------|
| number_of_reviews | 95.5 | 6.0 | 16x |
| host_is_superhost | 1 (yes) | 0 (no) | — |
| bedrooms | 2 | 1 | 2x |
| amenity_count | 48 | 38 | 1.3x |
| price | $159 | $173 | 0.92 |

High-occupancy listings are *cheaper* (r = −0.10), have more reviews, are superhosts, and have more bedrooms. Price and occupancy are nearly independent.

## Clustering
*(not started)*

## NLP
*(not started)*

### Classification — Occupancy Target (the harder problem)

After discovering the proxy revenue target is dominated by price prediction, we tackle the genuinely hard classification: **can we predict which listings will be highly occupied (≥162 days/year) using only property attributes?**

This is harder because occupancy depends on guest demand — pricing strategy, photo quality, host responsiveness, seasonality — things our features can't directly observe.

**Target:** top quartile of `estimated_occupancy_l365d` (≥162 days/year). 26% positive rate.
**Features:** clean set only (no reviews, no availability — leakage).

#### Complexity Ladder

| Step | Model | ROC-AUC | PR-AUC | F1 |
|------|-------|---------|--------|-----|
| 1 | Logistic Regression | 0.810 | 0.563 | 0.492 |
| 2 | LogReg (balanced) | 0.810 | 0.558 | 0.593 |
| 3 | Random Forest | **0.854** | **0.646** | 0.545 |
| 4 | XGBoost | 0.839 | 0.644 | 0.595 |
| 5 | XGBoost (threshold=0.25) | 0.839 | 0.644 | **0.628** |

**AUC 0.84 — genuinely hard.** This is predicting guest demand from property attributes alone. Compare to proxy revenue AUC 0.94 — the difference (0.10 AUC) represents the price signal that made the revenue target artificially easy.

**RF beats XGBoost on AUC** (0.854 vs 0.839) — consistent with our earlier finding that they're statistically tied, with RF sometimes edging ahead on this dataset.

**Optimal threshold is 0.25** — much lower than the default 0.50. The model is underconfident; it rarely predicts > 0.50 for the positive class. At threshold 0.25: F1 = 0.628, precision = 0.537, recall = 0.757.

#### What drives occupancy (permutation importance)

| Feature | AUC drop | Interpretation |
|---------|---------|---------------|
| host_is_superhost | +0.067 | Strongest signal — superhosts get booked more |
| host_listings_count | +0.055 | Professional hosts manage occupancy better |
| amenity_count | +0.026 | More amenities → more bookings |
| host_age_days | +0.020 | Experienced hosts perform better |
| minimum_nights | +0.019 | High min-nights restricts bookings |

**Completely different feature ranking from regression/proxy-revenue.** Price, bedrooms, and bathrooms — the regression dominators — barely matter for occupancy. Instead, **host quality signals** dominate: superhost status, experience, professionalism (listings count), and amenity richness.

This is the genuinely interesting finding: **what makes a listing expensive is not what makes it well-booked.** Price is about property attributes (size, location). Occupancy is about host quality (reputation, experience, effort). The two targets measure fundamentally different things.

#### Calibration

| Predicted | Actual | Gap |
|-----------|--------|-----|
| 0.04 | 0.09 | +0.05 |
| 0.30 | 0.32 | +0.02 |
| 0.50 | 0.53 | +0.03 |
| 0.69 | 0.58 | −0.11 |
| 0.88 | 0.77 | −0.11 |

Well-calibrated in the lower range, overconfident at the top. Probabilities below 0.50 are trustworthy; above 0.70 the model overestimates.

#### Comparison: Two classification targets

| Aspect | Proxy Revenue | Occupancy |
|--------|-------------|-----------|
| AUC | 0.939 | 0.839 |
| What it measures | Price × bookedness | Bookedness alone |
| Dominated by | Price prediction (63%) | Host quality signals |
| Top feature | host_listings_count | host_is_superhost |
| Genuinely novel? | Mostly re-solves regression | Yes — predicts demand |
| Practical value | Investor screening | Host improvement guidance |

**Both targets are reported.** Proxy revenue for the investor use case (high AUC, actionable threshold slider). Occupancy for the analytical insight (what drives demand vs what drives price — fundamentally different).

### Classification — Deep Investigation

#### Superhost leakage — confirmed

Airbnb awards superhost for 10+ stays/year, 90%+ response rate, <1% cancellation, 4.8+ rating. **Superhost status directly requires high occupancy — it IS the target.**

Superhosts: median 128 days occupancy. Non-superhosts: median 24 days (5.3x difference).

**Progressive feature removal:**

| Features removed | AUC | Δ from full |
|-----------------|-----|-------------|
| None (all clean) | 0.839 | — |
| − superhost | 0.824 | −0.015 |
| − superhost − response_rate | 0.822 | −0.017 |
| − superhost − response_rate − listings_count | 0.806 | −0.033 |
| **Property + spatial ONLY (no host)** | **0.773** | **−0.066** |

Host features contribute 0.066 AUC, but most of that signal is tautological.

#### Minimum nights — two distinct populations

| min_nights | % of listings | high_occ_rate | median occupancy |
|-----------|--------------|--------------|-----------------|
| 1–7 | 66% | 32–35% | 84–112 days |
| 15–30 | 1% | 46% | 135 days |
| **31–90** | **32%** | **10%** | **0 days** |
| 91–365 | 0.4% | 9% | 0 days |

**Sharp cliff at 30 days.** 32% of listings have min_nights ≥ 31 with near-zero occupancy — likely long-term rental conversions or Chicago regulatory compliance (STR license exemption for stays > 30 days). These are a fundamentally different business model, not failed short-term rentals.

#### Short-term only analysis

Filtering to min_nights ≤ 30 (5,162 listings, 68% of data):

| Population | Features | Best model | AUC | F1 |
|-----------|----------|-----------|-----|-----|
| All listings | All clean | RF | 0.854 | 0.645 |
| All listings | Property only | RF | 0.801 | 0.579 |
| Short-term only | All clean | RF | 0.807 | 0.594 |
| **Short-term only** | **Property only** | **RF** | **0.761** | **0.552** |

**AUC 0.761 is the fully honest number.** No host leakage, no min_nights freebie, no review features. It says: given a listing's physical attributes and location alone, we can predict high occupancy modestly better than chance.

About half of the original AUC 0.839 came from two "freebies":
- Superhost status (leaky): ~+0.07 AUC
- min_nights > 30 (trivial split): ~+0.05 AUC

#### Error analysis

**False negatives (72 high-occupancy listings we missed):** Not superhosts, further from downtown (7.7km vs 5.7km TP median), fewer amenities (44 vs 48). Successful listings that don't fit the profile — likely great photos, good pricing strategy, responsive hosts. These represent the irreducible noise floor: factors we can't observe in tabular data.

**False positives (193 predicted high but weren't):** Look perfect — superhost, downtown, lots of amenities, 2BR. But actual occupancy only 90 days (vs 246 for TPs). Listings that *should* book well but don't — possibly overpriced, bad photos, or poor guest experience.

#### Segment-level performance

| Segment | AUC | F1 | Notes |
|---------|-----|-----|-------|
| Entire home/apt | 0.834 | 0.652 | Best segment |
| Private room | 0.812 | 0.462 | Harder — depends on shared living situation |
| Q2 (mid-low price) | 0.853 | 0.697 | Sweet spot |
| Q1 (cheap) | 0.817 | 0.571 | Less differentiation |
| Downtown | 0.867 | 0.598 | Best discrimination, more variance |
| Middle ring | 0.829 | 0.676 | Best F1 |
| Suburbs | 0.815 | 0.595 | Less data, different dynamics |

#### Optuna HPO for classification

Best params: lr=0.044, depth=7, n_est=441, scale_pos_weight=3.48, gamma=1.43

| Model | AUC | F1 |
|-------|-----|-----|
| XGBoost (default) | 0.839 | 0.628 |
| XGBoost (Optuna) | 0.849 | 0.631 |

+0.01 AUC. `scale_pos_weight=3.48` (≈ inverse class ratio) and `gamma=1.43` (strong regularization) were the key finds.

### Classification — Final Summary

| Target | Honest AUC | Key driver | What it shows |
|--------|-----------|-----------|--------------|
| Proxy revenue (all features) | 0.939 | Price prediction | Easy target, mostly regression |
| Proxy revenue (decomposed) | 0.852 for price, 0.939 combined | Price dominates 63% | Target is too easy |
| Occupancy (all clean) | 0.839 | Superhost (leaky) | Inflated by tautological feature |
| Occupancy (no host, all listings) | 0.773 | Property + location | Honest but includes min_nights freebie |
| **Occupancy (no host, STR only)** | **0.761** | **Property + location** | **Fully honest** |

**What we learned:**
1. What drives price (size, location) is NOT what drives occupancy (host quality, amenities, minimum nights)
2. Superhost status is leaky — it's awarded for the outcome we're predicting
3. Chicago has two distinct populations: short-term rentals (68%) and long-term/regulated (32%)
4. The genuine predictive signal from property attributes to occupancy is AUC ~0.76 — modest but real
5. The irreducible gap is driven by unobservable factors: photos, pricing strategy, host responsiveness, guest experience

### Further Classification Investigation

#### Occupancy as regression (predicting days, not binary)
R² = 0.39, MAE = 55 days. The model overpredicts low-occupancy (predicts 65, actual 14) and underpredicts high-occupancy (predicts 168, actual 242) — classic regression to the mean. Using regression predictions as a classifier gives AUC 0.809, identical to direct classification. Neither approach cracks the problem — occupancy is genuinely hard to predict from property attributes.

#### The interesting 37% — moderate-price investment-grade listings
Investigation revealed a **flaw in the proxy revenue target**: moderate-price IG listings have median min_nights = 32 and occupancy = 45 days. They're long-term rentals gaming the formula `price × (30 - availability_30)`, not successful short-term rentals. This further validates our decision to report the occupancy target alongside proxy revenue.

#### False positive deep dive — the answer is pricing strategy
| Metric | False Positives | True Positives |
|--------|----------------|---------------|
| Price / neighbourhood median | **1.18x** (overpriced) | **0.92x** (underpriced) |
| availability_365 | 226 days | 194 days |
| host_age | 3091 days | 3156 days |

FPs are **overpriced by 18%** relative to their neighbourhood. TPs are underpriced by 8%. A 26pp gap. Not new listings, not blocking calendars — purely a pricing problem. The one thing our occupancy model can't see.

#### Temporal stability of occupancy (March vs June)
| Metric | Value |
|--------|-------|
| Occupancy correlation (March vs June) | r = 0.93 |
| Same top quartile in both snapshots | 86.3% |
| Overall agreement | 92.8% |
| Median occupancy change | 0 days |

Occupancy is a **durable property of listings**, not seasonal noise. 86% of top-quartile listings maintain that status across 3 months. This validates that a model trained on one snapshot should generalize.

#### Regression model as a classification feature — the system connects

The false positive analysis showed pricing strategy is the missing signal. Our regression model predicts "fair price" — the residual (actual − predicted) is a proxy for "overpriced/underpriced."

**Ablation (short-term only, XGBoost):**

| Features | AUC | F1 | Δ AUC |
|----------|-----|-----|-------|
| Clean features only | 0.797 | 0.585 | — |
| + price residual only | 0.805 | 0.593 | +0.008 |
| + predicted price only | 0.819 | 0.598 | +0.022 |
| **+ residual + predicted price** | **0.827** | **0.619** | **+0.030** |
| Property only (no host, no regression) | 0.753 | 0.545 | — |
| **Property only + regression features** | **0.785** | **0.566** | **+0.032** |

**+0.030 AUC — the biggest single classification improvement.** The regression model tells the classifier whether a listing is over/underpriced for its attributes. Overpriced listings don't book well. This connects the project into a genuine system: regression feeds classification.

The predicted price itself also helps — it captures "what the market says this listing is worth" independent of the host's actual pricing. For the fully clean model (no host features), regression features add +0.032 AUC, partially substituting for the host quality signal.

**The project narrative:** Regression answers "what should this cost?" → Classification answers "will it book?" → The gap between actual price and predicted price is the host's pricing error, and it predicts occupancy. The two models are not separate exercises — they're layers of the same system.

#### Regression residual helps proxy revenue too

| Features | AUC | F1 |
|----------|-----|-----|
| Proxy: clean features only | 0.939 | 0.794 |
| Proxy: + residual + predicted_price | **0.967** | **0.820** |

+0.028 AUC. The regression pipeline improves both classification targets — not just occupancy.

#### Spatial clustering of errors

Worst-performing neighbourhoods: Lincoln Park (48% accuracy), Lake View (56%), North Center (56%). These are Chicago's most desirable, competitive areas — where host quality differentiates and our model has no signal.

Best-performing: Portage Park (93%), West Ridge (88%). Less competitive markets where property attributes alone predict occupancy.

Errors aren't geographically biased (FP and FN centroids are nearly identical at ~6-7km from centre). They're concentrated in *competitive* neighbourhoods where listing differentiation depends on unobservable factors.

#### Multi-class occupancy (4 tiers)

| Tier | Occupancy range | Correctly classified |
|------|----------------|---------------------|
| Very Low | < 36 days | **62%** |
| Low | 36–102 days | 30% |
| High | 102–192 days | 34% |
| Very High | > 192 days | **64%** |

Very Low vs Very High: AUC = **0.905**. The model separates extremes well but can't distinguish the middle tiers (30-34% correct vs 25% chance). The broad "clearly good/bad" signals are capturable; fine distinctions require unobservable host quality.

#### Counterfactual pricing — most actionable finding

| Price vs neighbourhood median | High-occ rate | n |
|------------------------------|--------------|---|
| 70–85% (underpriced) | **39.8%** | 98 |
| 85–100% (fairly priced) | 31.7% | 82 |
| 100–115% (slightly over) | 31.6% | 79 |
| 115–130% (overpriced) | 23.3% | 60 |
| > 200% (very overpriced) | **11.8%** | 110 |

Monotonic relationship: underpriced listings have 3.4x the high-occupancy rate of very overpriced ones. This is the most actionable insight for hosts: **pricing below your neighbourhood median dramatically increases your booking probability.**

**Within-bin AUC stays at 0.77–0.86 across all price levels.** The model discriminates beyond price positioning — property attributes predict occupancy even after controlling for pricing strategy. For fairly-priced listings (85–115% of neighbourhood median): AUC = 0.811. This is the cleanest measure of what property attributes contribute to occupancy independent of pricing.

### Classification — What We Learned (full narrative)

1. **Proxy revenue is too easy a target** — 63% is just price prediction, AUC 0.94 is misleading
2. **Occupancy is the genuinely hard problem** — AUC 0.76–0.81 depending on feature honesty
3. **Superhost status and review counts are leaky** — they're awarded FOR the outcome we predict
4. **Chicago has two distinct markets** — short-term (68%) and long-term/regulated (32%), separated by the min_nights=30 cliff
5. **What drives price ≠ what drives occupancy** — price is about property attributes, occupancy is about host quality
6. **Regression feeds classification** — the pricing residual is the single best new feature (+0.030 AUC)
7. **Errors cluster in competitive neighbourhoods** — where host quality matters most and our features have no signal
8. **The model separates extremes well** (AUC 0.91) but can't make fine distinctions in the middle
9. **Pricing below neighbourhood median is the strongest occupancy lever** — 3.4x the high-occupancy rate of overpriced listings
10. **The irreducible gap is photos, responsiveness, and guest experience** — tabular features have a ceiling

## Clustering

### K Selection

| Method | Best K | Metric |
|--------|--------|--------|
| Silhouette | 7 (0.145) | Marginal improvement past K=3, no clear elbow |
| GMM BIC | 5–6 | BIC drops sharply to K=5, flattens after |
| K-Means inertia | No clear elbow | Smooth decline |

Silhouette scores are low across the board (0.12–0.15) — clusters aren't well-separated. Typical for heterogeneous real-world data. Used K=4 for interpretability.

### Cluster Profiles (K=4, K-Means, short-term only)

| | C0: Budget rooms | C1: Luxury large | C2: Downtown pro | C3: Suburban individual |
|--|-----------------|-----------------|------------------|----------------------|
| **Size** | 17% | 12% | 34% | 38% |
| **Room type** | 98% private | 100% entire | 84% entire | 100% entire |
| **Price** | $63 | $518 | $219 | $145 |
| **Accommodates** | 2 | 12 | 4 | 4 |
| **Dist to centre** | 9.2 km | 4.7 km | 3.3 km | 10.4 km |
| **Host listings** | 4 | 4 | 7 | 1 |
| **Superhost** | No | Yes | Yes | Yes |
| **Median occupancy** | 66 days | 102 days | **126 days** | 108 days |
| **High-occ rate** | 14.3% | 22.0% | **33.0%** | 25.3% |

**Key finding: Cluster 2 ("Downtown professional rentals") is the investment sweet spot** — not the most expensive, but the best-booked. Professionally managed, well-located, moderately priced. Validates the counterfactual pricing finding.

### Decision Tree Interpretation

`DecisionTreeClassifier(max_depth=3)` explains clusters with **90.4% accuracy** using: mean_price_1km, dist_to_centre, accommodates, bathrooms, room type.

### Advanced Clustering Methods

#### PCA Analysis
- 12 components for 80% variance, 18 for 95% — variance spread broadly, no dominant structure
- **Clustering improves on PCA-reduced features:** PCA(5) silhouette = 0.259 vs full features 0.134

#### GMM vs K-Means
- GMM assigns 100% of listings with >90% confidence — cleanly separated groups
- But ARI = 0.25 with K-Means — they found *different* clusters
- GMM likely exploits different feature subspaces

#### DBSCAN (density-based)
- eps=2.0: 4 clusters + 7.4% noise (outlier listings that don't fit any group)
- eps=5.0: only 2 clusters — data has two broad density regions, not many tight ones

#### Outcome-Informed Clustering — the most revealing approach

Clustering on [price, occupancy, distance, accommodates] only. Silhouette = 0.288 (2x better than full features).

| Cluster | Price | Occupancy | Distance | n | Interpretation |
|---------|-------|-----------|----------|---|---------------|
| 0 | $117 | 60 days | 12.9 km | 931 | Suburban underperformers |
| **1** | **$167** | **224 days** | **5.6 km** | **1160** | **High-performing mid-price** |
| **2** | **$169** | **48 days** | **5.3 km** | **1183** | **Downtown underperformers** |
| 3 | $638 | 90 days | 4.1 km | 338 | Luxury niche |

**The killer finding: Clusters 1 and 2 have identical price ($167 vs $169) and location (5.6 vs 5.3 km), but 224 vs 48 days occupancy.** Same observable attributes, 4.7x occupancy gap. The difference is entirely unobservable host behavior — pricing strategy, photos, responsiveness, guest experience.

This is the strongest quantitative evidence for the irreducible noise ceiling. No amount of feature engineering or model tuning can bridge this gap without new data modalities.

### Cluster Deep Dives

#### C1 vs C2: Same price, same location, 4.7x occupancy gap

Statistically significant differences (Mann-Whitney, p < 0.001):

| Feature | C1 (224 days) | C2 (48 days) |
|---------|--------------|-------------|
| host_is_superhost | Yes | No |
| host_age_days | 2959 | 2362 |
| host_listings_count | 3 (focused) | 5 (spread thin) |
| amenity_count | 47 | 40 |
| room_type | 84% entire | 71% entire |

Price, bedrooms, bathrooms, location, density — all identical. **The gap is entirely host behavior:** experienced, focused hosts with more amenities outperform newer hosts spread across more properties.

#### Cluster Stability

- **Across seeds:** ARI = 0.994 — K-Means is deterministic, clusters are robust
- **K=3 vs K=4:** ARI = 0.47 — going to 4 clusters discovers a genuinely new split
- **K=4 vs K=5:** ARI = 0.98 — K=5 just subdivides, no new structure
- **K-Means vs GMM:** ARI = 0.25 — fundamentally different clusterings
- **Stable core:** 28% of pairs always together, 71% never — bimodal assignment (clear membership, few boundary cases)

#### Model Performance by Cluster

**Regression:**

| Cluster | R² | MAE | Notes |
|---------|-----|-----|-------|
| 0 (budget rooms) | 0.30 | $46 | Worst — pricing depends on unobservable shared-living situation |
| 1 (luxury) | 0.69 | $164 | High variance, few listings |
| 2 (downtown pro) | **0.76** | $52 | Best — most homogeneous segment |
| 3 (suburban) | 0.58 | $37 | Moderate |

**Classification (occupancy):**

| Cluster | AUC | Notes |
|---------|-----|-------|
| 0 (budget rooms) | **0.86** | Best — simple signal (location + host quality) |
| 1 (luxury) | 0.74 | Worst — luxury occupancy depends on factors we can't see |
| 2 (downtown pro) | 0.78 | Moderate |
| 3 (suburban) | 0.78 | Moderate |

**Interesting asymmetry:** Budget rooms have the worst regression R² (0.30) but best classification AUC (0.86). Price is unpredictable but occupancy follows clear patterns. The opposite for luxury: price is more predictable (R² 0.69) but occupancy is not (AUC 0.74).

#### t-SNE Visualization

PCA 2D captures only 31.5% of variance — data doesn't live on a low-dimensional manifold.

t-SNE neighbour purity = **0.875** (1.0 = perfect, 0.25 = random). Clusters are visually well-separated despite low silhouette scores. Per-cluster:
- Cluster 0 (budget rooms): 0.946 — most distinct
- Cluster 3 (suburban): 0.900
- Cluster 2 (downtown pro): 0.858
- Cluster 1 (luxury): 0.739 — least pure, shares feature space with other segments

### What Clustering Adds to the Project

Clustering doesn't improve prediction — but it provides the clearest *explanation* for why our models plateau:
1. Property attributes determine which *segment* a listing belongs to
2. Within each segment, host behavior determines success or failure
3. Our models can identify segments (AUC ~0.80) but can't predict within-segment outcomes
4. The regression and classification models perform very differently across segments — this should inform how the webapp presents predictions (with confidence caveats per segment)
5. The C1 vs C2 finding is the definitive evidence: same observable attributes, 4.7x occupancy gap. The irreducible noise is real and quantifiable.

## SHAP Interpretability

### Global SHAP — Regression vs Classification

**Completely different feature rankings confirm regression and classification measure different things:**

| Rank | Regression (price) | |SHAP| | Classification (occupancy) | |SHAP| |
|------|-------------------|-------|---------------------------|-------|
| 1 | accommodates | 0.175 | host_is_superhost | 0.753 |
| 2 | bedrooms | 0.122 | amenity_count | 0.442 |
| 3 | bathrooms | 0.106 | host_age_days | 0.360 |
| 4 | mean_price_1km | 0.104 | dist_to_centre | 0.351 |
| 5 | dist_x_Private_room | 0.102 | mean_price_1km | 0.290 |
| 6 | beds | 0.051 | host_listings_count | 0.290 |

**Regression** is dominated by property size (accommodates, bedrooms, bathrooms) and location (mean_price_1km). These are the hedonic attribute prices — the implicit value of each property characteristic.

**Classification** is dominated by host quality (superhost, experience, amenity effort) and location. Property size barely matters for occupancy.

### SHAP Direction — key insights

**For regression (price):**
- accommodates, bedrooms, bathrooms, beds: all strongly positive (bigger = more expensive)
- dist_to_centre: negative (further from downtown = cheaper)
- mean_price_1km: positive (expensive neighbourhood = higher price)
- review_density: negative (r = −0.79) — listings with more frequent reviews are *cheaper*. High-volume budget listings get more reviews per day.
- review_scores_value: negative (r = −0.50) — listings rated as "good value" are literally cheaper

**For classification (occupancy):**
- **host_listings_count: negative (r = −0.75)** — more listings = *lower* occupancy per listing. Hosts spread across many properties perform worse than focused hosts. Contradicts "professional hosts are better" — it's actually "focused hosts outperform."
- minimum_nights: positive (r = +0.43) — surprising. Higher min_nights associates with *more* occupancy within the STR population. Possibly: hosts who set min 2-3 nights (vs 1) get fewer but longer stays, totaling more occupied days.
- instant_bookable: negative (r = −0.54) — instant bookable listings have *lower* occupancy. Counter-intuitive, but may reflect hosts who enable instant booking out of desperation for bookings.

### SHAP by Cluster — feature importance varies by segment

| Cluster | #1 Feature | #2 Feature | Key difference |
|---------|-----------|-----------|---------------|
| 0 (budget rooms) | amenity_count | host_is_superhost | Amenities matter most for cheap listings |
| 1 (mid-range) | host_is_superhost | amenity_count | Host quality dominates |
| 2 (downtown pro) | host_is_superhost | host_listings_count | Management scale matters here |
| 3 (luxury) | host_is_superhost | bathrooms | Property size re-emerges for luxury |

This is the novel contribution the brief calls for: **feature importance is not universal — what drives occupancy depends on the market segment.** For budget rooms, adding amenities matters most. For luxury, property size re-enters. For downtown professional rentals, how many other listings the host manages is key.

### Local SHAP Examples

**True Positive (occupancy=255 days, proba=0.88):**
```
Base rate:                    ~26%
+ host_age_days (experienced): +0.65
+ bedrooms (2+):              +0.65
+ superhost:                  +0.47
+ mean_price_1km (good area):  +0.43
- amenity_count (low):        -0.38
= Prediction:                 87.6%
```
An experienced superhost in a good neighbourhood with a decent-sized listing, despite fewer amenities.

**False Positive (occupancy=126 days, proba=0.76):**
```
Base rate:                     ~26%
+ superhost:                   +0.81
+ longitude (good location):   +0.76
+ host_age_days:               +0.47
- listing_density_1km (saturated): -0.58
- mean_price_1km:              -0.15
= Prediction:                  75.6%
```
Superhost in a good location — but the model missed that the micro-market is *saturated* with competitors. The density signal tried to pull the prediction down but couldn't overcome the strong superhost signal. This is the model's blind spot: it weights host quality too heavily relative to competitive dynamics.

## Final Test Set Evaluation

**Computed exactly once. These are the reported numbers.**

| Task | Model | Val | **Test** | Gap |
|------|-------|-----|----------|-----|
| **Regression** | XGBoost (Optuna) | R²=0.836 | **R²=0.846** | +0.010 |
| Classification (proxy rev) | XGBoost (clean) | AUC=0.939 | **AUC=0.918** | −0.021 |
| Classification (occupancy) | XGBoost (clean, STR) | AUC=0.797 | **AUC=0.814** | +0.017 |
| Classification (occ+reg) | XGBoost + reg features | AUC=0.827 | **AUC=0.836** | +0.009 |

### Regression — Test Details
- R² = **0.846**, RMSE = 0.313, MAE = $50.59, Median error = $22.98
- Within ±15%: **51.0%** (best ever — better than any val split)
- Test R² (0.846) falls within the 5-seed range [0.819, 0.855] — consistent with expectations

### Classification — Test Details
- **Proxy revenue** AUC dropped 0.021 from val — expected, as this target was flagged as overfit from extensive val-set model selection
- **Occupancy** AUC *improved* 0.017 — the harder, more honest target held up better
- **Regression → classification lift** confirmed on test: +0.021 AUC from adding pricing residual and predicted price

### Test vs Val Assessment
No collapse. Regression improved, proxy revenue dropped modestly, occupancy improved. The system works as described. The multi-seed validation correctly predicted the test range.

## Key Observations
- Price column has 923 nulls out of 8,604 rows (~10.7% missing)
- 79 raw columns available — rich feature set including spatial, text, host, and review data
- The dataset includes `estimated_revenue_l365d` and `estimated_occupancy_l365d` columns — explored for classification target, chose proxy revenue instead
- Data cleaning (outlier removal) contributed more R² improvement than any model change
- Leakage detection was critical: price_per_person inflated regression R² by ~0.14; review features inflated classification AUC by ~0.13
- NLP features are redundant with structured features when structured features are strong
- Multi-seed validation reveals ±0.013 R² variance — most model-vs-model comparisons are within noise
- The model is data-limited, not model-limited (learning curve still climbing at 100%)
