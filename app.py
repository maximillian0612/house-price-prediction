"""
app.py
------
PROJECT 3: House Price Prediction

STREAMLIT APPLICATION ONLY. Loads the already-trained pipeline from disk.
Uses the SAME add_engineered_features() from features.py that train.py
uses, so training and serving never compute features differently.

Run:
    streamlit run app.py
"""

import os

import joblib
import pandas as pd
import streamlit as st

from features import add_engineered_features

st.set_page_config(page_title="California House Price Predictor", page_icon="🏠", layout="centered")

MODEL_PATH = "house_price_model.joblib"
OCEAN_PROXIMITY_OPTIONS = ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"]


@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"{MODEL_PATH} not found. Run `python train.py` first.")
        st.stop()
    return joblib.load(MODEL_PATH)


pipeline = load_model()

st.title("🏠 California House Price Predictor")
st.write(
    "Predicts median house value for a California census block group (1990 "
    "census data) from location and neighborhood characteristics, using a "
    "linear regression pipeline."
)

st.subheader("Location")
col1, col2 = st.columns(2)
with col1:
    longitude = st.number_input(
        "Longitude", min_value=-124.35, max_value=-114.31, value=-118.49, step=0.01, format="%.2f"
    )
with col2:
    latitude = st.number_input(
        "Latitude", min_value=32.54, max_value=41.95, value=34.26, step=0.01, format="%.2f"
    )

ocean_proximity = st.selectbox("Ocean proximity", OCEAN_PROXIMITY_OPTIONS, index=0)

st.map(pd.DataFrame({"lat": [latitude], "lon": [longitude]}), zoom=5, size=200)

st.subheader("Neighborhood characteristics")
st.caption(
    "These are TOTALS for the entire census block group (roughly a few city "
    "blocks, ~1,400 people on average) -- not per-house figures. That's how "
    "the original 1990 census data is structured."
)
col3, col4 = st.columns(2)
with col3:
    housing_median_age = st.number_input("Housing median age (years)", min_value=1, max_value=52, value=29, step=1)
    total_rooms = st.number_input("Total rooms (block group)", min_value=2, max_value=40000, value=2127, step=10)
    total_bedrooms = st.number_input("Total bedrooms (block group)", min_value=1, max_value=6500, value=435, step=5)
with col4:
    population = st.number_input("Population (block group)", min_value=3, max_value=36000, value=1166, step=10)
    households = st.number_input("Households (block group)", min_value=1, max_value=6100, value=409, step=5)

st.subheader("Economics")
median_income = st.number_input(
    "Median income (tens of thousands, $)",
    min_value=0.5, max_value=15.0, value=3.53, step=0.1,
    help="Original dataset's scale: 3.53 means $35,300/year. Capped at 15.0 (= $150,000+).",
)

predict_clicked = st.button("🔍 Predict Price", type="primary")

if predict_clicked:
    input_df = pd.DataFrame([{
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income,
        "ocean_proximity": ocean_proximity,
    }])
    input_df = add_engineered_features(input_df)

    prediction = pipeline.predict(input_df)[0]
    prediction_display = max(0.0, prediction)

    st.success(f"### Predicted median house value: **${prediction_display:,.0f}**")

    if prediction < 0:
        st.warning(
            f"The raw model output was ${prediction:,.0f} (negative). Linear "
            "regression has no built-in constraint that price must be positive "
            "-- this happens for inputs the model finds highly atypical. "
            "Shown as $0 above."
        )
    elif prediction > 500_001:
        st.info(
            "Training data caps at $500,001 (a 1990 census top-coding artifact), "
            "so predictions above that are extrapolating past what the model saw "
            "in training -- treat this as 'very high', not a precise figure."
        )

    with st.expander("What was sent to the model"):
        st.dataframe(input_df, hide_index=True, use_container_width=True)

st.divider()
st.caption(
    "Model: scikit-learn Pipeline (impute + scale/one-hot encode + Linear "
    "Regression) trained on the 1990 California census housing dataset "
    "(20,640 block groups)."
)
