"""
features.py
------------
Shared feature engineering, imported by BOTH train.py and app.py.

WHY THIS FILE EXISTS:
If train.py and app.py each computed engineered features independently,
a change to one without the other creates "training/serving skew" -- the
model would be trained on features computed one way but served on features
computed a slightly different way, causing silent, hard-to-debug accuracy
loss in production. Sharing this function is the fix: one function, two
callers, engineered the same way in both places by construction.
"""

import pandas as pd

NUMERIC_FEATURES = [
    "longitude",
    "latitude",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "median_income",
    "rooms_per_household",
    "bedrooms_per_room",
    "population_per_household",
]

CATEGORICAL_FEATURES = ["ocean_proximity"]

TARGET = "median_house_value"


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds 3 derived features that are more informative than the raw counts
    alone, since total_rooms/total_bedrooms/population/households are
    aggregated over an entire census block group, not per house:

        rooms_per_household       = total_rooms / households
        bedrooms_per_room         = total_bedrooms / total_rooms
        population_per_household  = population / households

    Returns a NEW DataFrame; does not mutate the input in place.
    """
    df = df.copy()
    df["rooms_per_household"] = df["total_rooms"] / df["households"]
    df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
    df["population_per_household"] = df["population"] / df["households"]
    return df
