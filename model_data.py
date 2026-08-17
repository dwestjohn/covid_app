import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


REGION_MAP = {
    "Maine": "New England",
    "Rhode Island": "New England",
    "Vermont": "New England",
    "Connecticut": "New England",
    "New Hampshire": "New England",
    "Massachusetts": "New England",
    "New York": "Mid Atlantic",
    "New York City": "Mid Atlantic",
    "New Jersey": "Mid Atlantic",
    "Pennsylvania": "Mid Atlantic",
    "District of Columbia": "Mid Atlantic",
    "Virginia": "Southern",
    "West Virginia": "Southern",
    "Kentucky": "Southern",
    "Delaware": "Southern",
    "Maryland": "Southern",
    "North Carolina": "Southern",
    "South Carolina": "Southern",
    "Tennessee": "Southern",
    "Arkansas": "Southern",
    "Louisiana": "Southern",
    "Florida": "Southern",
    "Georgia": "Southern",
    "Alabama": "Southern",
    "Mississippi": "Southern",
    "Michigan": "Mid West",
    "North Dakota": "Mid West",
    "South Dakota": "Mid West",
    "Iowa": "Mid West",
    "Minnesota": "Mid West",
    "Kansas": "Mid West",
    "Nebraska": "Mid West",
    "Ohio": "Mid West",
    "Indiana": "Mid West",
    "Illinois": "Mid West",
    "Wisconsin": "Mid West",
    "Missouri": "Mid West",
    "Texas": "South West",
    "Arizona": "South West",
    "New Mexico": "South West",
    "Oklahoma": "South West",
    "Montana": "Rocky Mountains",
    "Idaho": "Rocky Mountains",
    "Colorado": "Rocky Mountains",
    "Utah": "Rocky Mountains",
    "Wyoming": "Rocky Mountains",
    "Nevada": "Rocky Mountains",
    "California": "Pacific Coastal",
    "Oregon": "Pacific Coastal",
    "Washington": "Pacific Coastal",
    "Alaska": "North West",
    "Hawaii": "Oceanic",
    "Puerto Rico": "Caribbean",
}


def clean_age_group(value: str) -> float:
    age_map = {
        "Under 1 year": 1,
        "0-17 years": 10,
        "1-4 years": 10,
        "5-14 years": 10,
        "15-24 years": 20,
        "18-29 years": 20,
        "25-34 years": 30,
        "30-39 years": 30,
        "35-44 years": 40,
        "40-49 years": 40,
        "45-54 years": 50,
        "50-64 years": 50,
        "55-64 years": 60,
        "65-74 years": 70,
        "75-84 years": 80,
        "85 years and over": 90,
    }
    return float(age_map.get(value, value))


@st.cache_data(show_spinner=False)
def load_training_frame() -> pd.DataFrame:
    frame = pd.read_csv("covid19.csv", low_memory=False)
    frame = frame[
        ["Group", "Year", "Month", "State", "Sex", "Age Group", "COVID-19 Deaths"]
    ].rename(columns={"COVID-19 Deaths": "Deaths", "Age Group": "Age"})
    frame = frame[frame["Deaths"].notna()].dropna()
    frame = frame[frame["Group"] == "By Month"].drop(columns=["Group"])
    frame = frame[frame["Sex"] != "All Sexes"]
    frame = frame[frame["Age"] != "All Ages"]
    frame = frame[frame["State"] != "United States"]
    frame["Age"] = frame["Age"].apply(clean_age_group)
    frame["State"] = frame["State"].replace(REGION_MAP)
    frame = frame.rename(columns={"State": "Region"})
    frame["Deaths"] = frame["Deaths"].astype(str).str.replace(",", "", regex=False)
    frame["Deaths"] = pd.to_numeric(frame["Deaths"])
    return frame


@st.cache_resource(show_spinner=False)
def get_model_bundle() -> dict:
    frame = load_training_frame().copy()

    le_region = LabelEncoder()
    le_sex = LabelEncoder()
    frame["Region"] = le_region.fit_transform(frame["Region"])
    frame["Sex"] = le_sex.fit_transform(frame["Sex"])

    features = frame.drop(columns=["Deaths"])
    target = (frame["Deaths"] > 0).astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.03, random_state=1
    )
    scaler = MinMaxScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = LogisticRegression(solver="lbfgs", max_iter=500)
    model.fit(x_train_scaled, y_train)
    predictions = model.predict(x_test_scaled)

    return {
        "model": model,
        "le_region": le_region,
        "le_sex": le_sex,
        "scaler": scaler,
        "accuracy": model.score(x_test_scaled, y_test),
        "classification_report": classification_report(y_test, predictions),
        "feature_columns": list(features.columns),
    }


def predict_probabilities(
    year: int, month: int, region: str, sex: str, age: int
) -> np.ndarray:
    bundle = get_model_bundle()
    row = pd.DataFrame(
        [[year, month, region, sex, age]],
        columns=bundle["feature_columns"],
    )
    row["Region"] = bundle["le_region"].transform(row["Region"])
    row["Sex"] = bundle["le_sex"].transform(row["Sex"])
    row_scaled = bundle["scaler"].transform(row.astype(float))
    return bundle["model"].predict_proba(row_scaled)[0]
