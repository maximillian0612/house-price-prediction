"""
train.py
--------
PROJECT 3: House Price Prediction

TRAINING / EVALUATION SCRIPT ONLY. No Streamlit code lives here.

Pipeline:
    raw features -> engineered features -> ColumnTransformer(
        numeric: median-impute + StandardScaler,
        categorical: mode-impute + OneHotEncoder
    ) -> Regressor -> predicted price ($)

Compares LinearRegression, RidgeCV, and LassoCV; keeps whichever has the
lowest test RMSE.

Outputs:
    house_price_model.joblib
    metrics.json
    screenshots/geographic_distribution.png
    screenshots/target_distribution.png
    screenshots/correlation_heatmap.png
    screenshots/residuals.png
    screenshots/coefficients.png

Run:
    python train.py
    python train.py --test-size 0.25 --random-state 7 --cv-folds 10
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, RidgeCV, LassoCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

from features import add_engineered_features, NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET

DATA_PATH = Path("data/housing.csv")
DATA_URL = "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv"
SCREENSHOTS_DIR = Path("screenshots")
MODEL_PATH = Path("house_price_model.joblib")
METRICS_PATH = Path("metrics.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the house price regression pipeline.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5, help="Folds used internally by RidgeCV/LassoCV for alpha selection.")
    return parser.parse_args()


def load_data() -> pd.DataFrame:
    """Loads from local cache if present, else downloads and caches it."""
    if DATA_PATH.exists():
        print(f"Loading cached data from {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)
    else:
        print(f"Downloading data from {DATA_URL}")
        df = pd.read_csv(DATA_URL)
        DATA_PATH.parent.mkdir(exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
        print(f"Cached to {DATA_PATH}")
    return df


def inspect_data(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("DATA INSPECTION")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())

    missing = df.isnull().sum()
    print("\nMissing values (columns with >0 only):")
    print(missing[missing > 0] if missing.sum() > 0 else "None")

    print("\nocean_proximity value counts:")
    print(df["ocean_proximity"].value_counts())

    print("\nTarget (median_house_value) stats:")
    print(df["median_house_value"].describe())

    capped = (df["median_house_value"] == 500001.0).sum()
    print(f"\nRows exactly at the $500,001 cap: {capped} ({capped/len(df):.1%}) "
          f"-- a known top-coding artifact in this 1990 census data, not a data error.")

    print("\nNOTE: total_rooms, total_bedrooms, population, and households are "
          "aggregated over the ENTIRE census block group, not per house. This is "
          "why we engineer per-household ratios below instead of using the raw counts alone.")


def plot_eda(df: pd.DataFrame) -> None:
    # Geographic scatter -- the single most recognizable plot for this dataset
    fig, ax = plt.subplots(figsize=(9, 8))
    scatter = ax.scatter(
        df["longitude"], df["latitude"],
        c=df["median_house_value"], cmap="viridis",
        s=np.clip(df["population"] / 50, 5, 200), alpha=0.4,
    )
    plt.colorbar(scatter, label="Median House Value ($)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("California Housing Prices by Location (point size = population)")
    path = SCREENSHOTS_DIR / "geographic_distribution.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nSaved {path}")

    # Target distribution -- shows the cap artifact visually
    plt.figure(figsize=(8, 5))
    plt.hist(df["median_house_value"], bins=50, edgecolor="black")
    plt.axvline(500001, color="red", linestyle="--", label="Census cap ($500,001)")
    plt.xlabel("Median House Value ($)")
    plt.ylabel("Count")
    plt.title("Target Distribution")
    plt.legend()
    path = SCREENSHOTS_DIR / "target_distribution.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")

    # Correlation heatmap
    numeric_df = df.select_dtypes(include=[np.number])
    plt.figure(figsize=(9, 7))
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    path = SCREENSHOTS_DIR / "correlation_heatmap.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipeline, NUMERIC_FEATURES),
        ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def regression_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def plot_residuals(y_true, y_pred, model_name: str) -> None:
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0].scatter(y_pred, y_true, alpha=0.3, s=15)
    axes[0].plot(lims, lims, "r--", label="Perfect prediction")
    axes[0].set_xlabel("Predicted Price ($)")
    axes[0].set_ylabel("Actual Price ($)")
    axes[0].set_title(f"Predicted vs Actual -- {model_name}")
    axes[0].legend()

    axes[1].scatter(y_pred, residuals, alpha=0.3, s=15)
    axes[1].axhline(0, color="red", linestyle="--")
    axes[1].set_xlabel("Predicted Price ($)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")
    axes[1].set_title("Residual Plot")

    plt.tight_layout()
    path = SCREENSHOTS_DIR / "residuals.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_coefficients(pipeline: Pipeline, model_name: str) -> None:
    """
    Coefficients are on preprocessed features (standardized numeric +
    one-hot categorical), so magnitude is roughly comparable -- same
    principle used for the Iris coefficient plot in Project 2.
    """
    regressor = pipeline.named_steps["regressor"]
    if not hasattr(regressor, "coef_"):
        print(f"{model_name} has no linear coefficients to plot.")
        return

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    coefs = regressor.coef_
    order = np.argsort(np.abs(coefs))[::-1]

    plt.figure(figsize=(9, 7))
    plt.barh(range(len(coefs)), coefs[order][::-1])
    plt.yticks(range(len(coefs)), [feature_names[i] for i in order][::-1])
    plt.xlabel("Coefficient (on preprocessed features)")
    plt.title(f"Feature Coefficients -- {model_name}")
    plt.axvline(0, color="black", linewidth=0.8)
    plt.tight_layout()
    path = SCREENSHOTS_DIR / "coefficients.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")

    print(f"\nTop 3 positive price drivers ({model_name}):")
    for i in np.argsort(coefs)[::-1][:3]:
        print(f"  {feature_names[i]:35s} {coefs[i]:+,.0f}")
    print(f"Top 3 negative price drivers ({model_name}):")
    for i in np.argsort(coefs)[:3]:
        print(f"  {feature_names[i]:35s} {coefs[i]:+,.0f}")


def main() -> None:
    args = parse_args()
    SCREENSHOTS_DIR.mkdir(exist_ok=True)

    df = load_data()
    inspect_data(df)
    plot_eda(df)

    df = add_engineered_features(df)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )
    print("\n" + "=" * 60)
    print("TRAIN / TEST SPLIT")
    print("=" * 60)
    print(f"Train samples: {X_train.shape[0]}")
    print(f"Test samples:  {X_test.shape[0]}")

    alphas = np.logspace(-3, 3, 25)
    candidates = {
        "LinearRegression": LinearRegression(),
        "RidgeCV": RidgeCV(alphas=alphas, cv=args.cv_folds),
        "LassoCV": LassoCV(alphas=alphas, cv=args.cv_folds, max_iter=20000, random_state=args.random_state),
    }

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print("(RidgeCV/LassoCV each internally cross-validate on the TRAINING set only")
    print(" to pick alpha -- the test set below is touched once, at the very end,")
    print(" to pick among these 3 already-finished candidates.)\n")

    comparison_table = {}
    fitted_pipelines = {}

    for name, regressor in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("regressor", regressor),
        ])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        metrics = regression_metrics(y_test, y_pred)

        alpha_str = ""
        if hasattr(regressor, "alpha_"):
            metrics["selected_alpha"] = float(regressor.alpha_)
            alpha_str = f" (alpha={regressor.alpha_:.4g})"

        comparison_table[name] = metrics
        fitted_pipelines[name] = pipeline

        print(f"{name:18s}{alpha_str:16s} MAE=${metrics['mae']:,.0f}  RMSE=${metrics['rmse']:,.0f}  R2={metrics['r2']:.4f}")

        if name == "LassoCV":
            n_zero = int(np.sum(regressor.coef_ == 0))
            print(f"{'':18s}{'':16s} -> Lasso zeroed out {n_zero}/{len(regressor.coef_)} coefficients")

    best_name = min(comparison_table, key=lambda k: comparison_table[k]["rmse"])
    best_pipeline = fitted_pipelines[best_name]
    best_metrics = comparison_table[best_name]

    print(f"\nSelected model: {best_name} (lowest test RMSE)")
    print(f"Final test metrics -- MAE=${best_metrics['mae']:,.0f}  RMSE=${best_metrics['rmse']:,.0f}  R2={best_metrics['r2']:.4f}")

    y_pred_best = best_pipeline.predict(X_test)
    plot_residuals(y_test, y_pred_best, best_name)
    plot_coefficients(best_pipeline, best_name)

    joblib.dump(best_pipeline, MODEL_PATH)
    print(f"\nSaved best pipeline ({best_name}) -> {MODEL_PATH}")

    metrics_out = {
        "best_model": best_name,
        "test_metrics": best_metrics,
        "comparison_table": comparison_table,
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "test_size": args.test_size,
        "random_state": args.random_state,
        "cv_folds": args.cv_folds,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"Saved {METRICS_PATH}")

    print("\nDone. Run 'streamlit run app.py' next.")


if __name__ == "__main__":
    main()
