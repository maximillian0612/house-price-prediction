# 🏠 California House Price Prediction

Predicts median house value for a California census block group from
location and neighborhood characteristics, using a scikit-learn regression
pipeline served through Streamlit.

## Overview

| | |
|---|---|
| **Task** | Regression (continuous target) |
| **Model** | Linear Regression (selected over RidgeCV / LassoCV) |
| **Preprocessing** | `ColumnTransformer`: median-impute + StandardScaler (numeric), mode-impute + OneHotEncoder (categorical) |
| **Dataset** | California Housing, 1990 census (20,640 block groups) |
| **Test MAE** | $49,645 |
| **Test RMSE** | $69,127 |
| **Test R²** | 0.635 |

## Dataset

The classic California housing dataset (1990 census, block-group level) —
the same one used throughout Aurélien Géron's *Hands-On Machine Learning*.
Unlike Iris, it's genuinely messy: **207 missing values** in `total_bedrooms`,
one categorical column (`ocean_proximity`), and a **target capped at
$500,001** (965 rows / 4.7% sit exactly at that value — 1990-era census
top-coding, not a data error).

One important nuance: `total_rooms`, `total_bedrooms`, `population`, and
`households` are **totals for the entire block group** (roughly a few city
blocks), not per-house figures. `features.py` derives three per-household
ratios from them, which the model actually uses instead of the raw totals.

## Model Comparison

| Model | Test MAE | Test RMSE | Test R² | Selected α |
|---|---|---|---|---|
| **LinearRegression** | **$49,645** | **$69,127** | **0.6353** | — |
| RidgeCV | $49,652 | $69,135 | 0.6353 | 1.0 |
| LassoCV | $49,648 | $69,131 | 0.6353 | 3.16 |

All three land within ~$10 MAE of each other. That's not a bug — with
16,512 training rows against only 16 model features, there's little
overfitting for regularization to fix, so Ridge and Lasso converge to
almost the same solution as plain OLS. Regularization earns its keep when
features ≫ samples or multicollinearity is severe; neither applies here at
this scale. LassoCV's own feature selection confirms this: it only zeroed
out **one** coefficient (`ocean_proximity_<1H OCEAN`, the most common
category at 44% of rows — effectively adopting it as an implicit
reference level), rather than aggressively pruning.

## Architecture

```
Raw input (9 features)
        ↓
features.py: + rooms_per_household, bedrooms_per_room, population_per_household
        ↓
ColumnTransformer
   ├─ numeric (11 cols):      median impute → StandardScaler
   └─ categorical (1 col):    mode impute → OneHotEncoder
        ↓
Linear Regression
        ↓
Predicted median house value ($)
```

`features.py` is imported by **both** `train.py` and `app.py` — the same
"single source of truth" pattern as Project 2, but doing real work here:
if the app computed `rooms_per_household` even slightly differently than
training did, that's training/serving skew, and the model would silently
degrade in production without any error being thrown.

## Results

**Where the data is, geographically** (built entirely from `longitude`/`latitude`
— no map library used):

![Geographic distribution](screenshots/geographic_distribution.png)

The Bay Area and LA coastal strip light up yellow (expensive); inland
Central Valley stays purple (cheap) — matches real California housing
geography.

**Predicted vs. actual, and residuals:**

![Residuals](screenshots/residuals.png)

Two honest findings from this plot, not smoothed over:

1. **Some predictions go negative.** Plain linear regression has no
   constraint that price ≥ 0, so highly atypical inputs can produce
   nonsensical negative output. `app.py` clamps this to $0 for display and
   shows a warning when it happens, rather than silently showing a
   negative price.
2. **The clean diagonal line in the residual plot is the $500,001 cap**,
   not model error: for every house whose *true* value is capped there,
   `residual = 500001 − predicted`, which traces a perfect line as
   predicted price varies. The EDA finding and the residual plot are
   showing the same artifact from two angles.

**Feature coefficients:**

![Coefficients](screenshots/coefficients.png)

`median_income` is the strongest positive driver ($+78,906 per standardized
unit) — unsurprising. `ocean_proximity_ISLAND` is stronger still, but from
only 5 rows in the whole dataset, so treat that one as noisy. More
interesting: `population` (−$46,276) and `households` (+$40,149) point in
*opposite* directions despite counting related things in the same block
group. That's **multicollinearity**, confirmed by the correlation matrix
below (`population`/`households` correlate at r=0.91) — individual
coefficients become unstable when inputs are this correlated, even though
the model's overall *predictions* stay accurate. This is precisely the
failure mode Ridge regression exists to stabilize, even though — as the
comparison table shows — it didn't move the accuracy needle at this
dataset's scale.

![Correlation heatmap](screenshots/correlation_heatmap.png)

## Known Limitations

- **Negative predictions are possible** (handled, not hidden — see above).
- **Predictions above $500,001 are extrapolation**, not confident output,
  since the model never saw a true value above the census cap.
- **Individual coefficients for the room/population/household group are
  unstable** due to multicollinearity, even though aggregate accuracy is
  fine — don't over-interpret any single one of those coefficients alone.
- **Purely linear**: assumes a constant-slope relationship between
  geography and price across the whole state, which understates real,
  local geographic effects (a linear model can't represent "expensive
  pocket surrounded by cheap areas" the way a tree-based model could).

## Project Structure

```
house-price-prediction/
├── features.py                  # Shared feature engineering (train.py + app.py both import this)
├── train.py                     # Loads data, compares 3 models, evaluates, saves best pipeline
├── app.py                       # Streamlit inference app (loads saved model only)
├── data/
│   └── housing.csv               # Cached automatically on first train.py run
├── house_price_model.joblib      # Saved best pipeline
├── metrics.json                  # Full comparison table + selected model, written by train.py
├── requirements.txt
├── README.md
├── notebooks/
│   └── exploration.ipynb         # Not built yet
└── screenshots/
    ├── geographic_distribution.png
    ├── target_distribution.png
    ├── correlation_heatmap.png
    ├── residuals.png
    └── coefficients.png
```

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train (downloads + caches the dataset on first run, ~10-20 sec to train)
python train.py

# 3. Launch the app
streamlit run app.py
```

Optional flags for `train.py`: `--test-size`, `--random-state`, `--cv-folds`
(the latter controls RidgeCV/LassoCV's internal alpha-search folds).

**Try in the app:** longitude `-122.27`, latitude `37.87`, ocean proximity
`NEAR BAY`, median income `8.0` → should predict well above $400,000
(Berkeley-area, high-income profile). Then try longitude `-119.0`, latitude
`36.5`, ocean proximity `INLAND`, median income `1.5` → should predict well
under $100,000 (rural Central Valley, low-income profile).

**Common issues:**
- `house_price_model.joblib not found` when launching the app → run
  `python train.py` first, and run `streamlit run app.py` from inside the
  `house-price-prediction/` folder.
- First `train.py` run needs internet access to fetch `data/housing.csv`
  (from a public GitHub-hosted CSV); every run after that uses the local
  cache.

## Tech Stack

Python · scikit-learn · pandas · NumPy · Matplotlib · Seaborn · Streamlit · joblib

## Key Engineering Decisions

- **Shared `features.py`**: prevents training/serving skew on the
  engineered ratio features — the same bug class that's easy to introduce
  the moment feature engineering exists outside the raw dataset columns.
- **`ColumnTransformer`** cleanly separates numeric and categorical
  preprocessing in one pipeline, rather than hand-rolling separate
  transform steps and hoping column order stays aligned.
- **Model selection methodology**: RidgeCV/LassoCV each tune their own
  `alpha` using cross-validation on the *training* set only; the held-out
  test set is touched exactly once, to pick among 3 already-finished
  candidates — not used in a tuning loop.
- **Model limitations surfaced, not hidden**: negative predictions are
  clamped with a visible warning in the app rather than silently shown;
  the README documents the cap-extrapolation and multicollinearity issues
  instead of only reporting the headline R².

---

*Part of a 7-project AI/ML portfolio building toward AI/ML Engineer
internship readiness. Project 1: MNIST Digit Recognition (dense neural
network). Project 2: Iris Flower Classification (multiclass logistic
regression).*
