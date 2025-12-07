import streamlit as st
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
import joblib

# -------------------------------------------------------
# 1. Page Config (must be FIRST Streamlit command)
# -------------------------------------------------------
st.set_page_config(
    page_title="OCD Medication Prediction",
    layout="wide"
)

# -------------------------------------------------------
# 2. Load Model & Metadata
# -------------------------------------------------------
MODEL_PATH = "ocd_medication_catboost_model.pkl"
META_PATH = "ocd_model_metadata.pkl"

@st.cache_resource
def load_model_and_meta():
    model = joblib.load(MODEL_PATH)
    metadata = joblib.load(META_PATH)
    return model, metadata

model, metadata = load_model_and_meta()
feature_columns = metadata["feature_columns"]
categorical_columns = metadata["categorical_columns"]

# -------------------------------------------------------
# 3. Helper Functions
# -------------------------------------------------------
def comorb_to_int(x):
    """Convert Yes/No-like values to 1/0."""
    if isinstance(x, str):
        x_lower = x.strip().lower()
        if x_lower in ["yes", "y", "true", "1"]:
            return 1
    return 0

def preprocess_input(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same feature engineering as in the training notebook."""
    df_new = raw_df.copy()

    # OCD Diagnosis Date → Year / Month (only if present)
    if "OCD Diagnosis Date" in df_new.columns:
        df_new["OCD Diagnosis Date"] = pd.to_datetime(
            df_new["OCD Diagnosis Date"], errors="coerce"
        )
        df_new["OCD_Diagnosis_Year"] = df_new["OCD Diagnosis Date"].dt.year
        df_new["OCD_Diagnosis_Month"] = df_new["OCD Diagnosis Date"].dt.month
        df_new.drop(columns=["OCD Diagnosis Date"], inplace=True)

    # Previous Diagnoses
    if "Previous Diagnoses" in df_new.columns:
        df_new["Previous Diagnoses"] = df_new["Previous Diagnoses"].fillna("None")

    # YBOCS_Total = Obsessions + Compulsions
    if (
        "Y-BOCS Score (Obsessions)" in df_new.columns
        and "Y-BOCS Score (Compulsions)" in df_new.columns
    ):
        df_new["YBOCS_Total"] = (
            df_new["Y-BOCS Score (Obsessions)"]
            + df_new["Y-BOCS Score (Compulsions)"]
        )

    # Duration → grouped
    if "Duration of Symptoms (months)" in df_new.columns:
        df_new["Symptoms_Duration_Group"] = pd.cut(
            df_new["Duration of Symptoms (months)"],
            bins=[-1, 12, 36, 120, 300],
            labels=["Short", "Medium", "Long", "Very Long"]
        )

    # Comorbidities
    if "Depression Diagnosis" in df_new.columns:
        df_new["Depression Diagnosis_bin"] = df_new["Depression Diagnosis"].apply(comorb_to_int)
    if "Anxiety Diagnosis" in df_new.columns:
        df_new["Anxiety Diagnosis_bin"] = df_new["Anxiety Diagnosis"].apply(comorb_to_int)
    if all(col in df_new.columns for col in ["Depression Diagnosis_bin", "Anxiety Diagnosis_bin"]):
        df_new["Comorbidity_Count"] = df_new[["Depression Diagnosis_bin", "Anxiety Diagnosis_bin"]].sum(axis=1)

    # Ensure all feature columns exist (missing → NaN)
    for col in feature_columns:
        if col not in df_new.columns:
            df_new[col] = np.nan

    # Keep same column order as training
    df_new = df_new[feature_columns]

    return df_new

def predict_medication(input_df: pd.DataFrame):
    """Run prediction using CatBoost with correct cat_feature indices."""
    processed = preprocess_input(input_df)

    cat_feature_indices = [
        processed.columns.get_loc(c) for c in categorical_columns
        if c in processed.columns
    ]

    pool = Pool(processed, cat_features=cat_feature_indices)
    pred = model.predict(pool)[0]          # class label
    proba = model.predict_proba(pool)[0]   # class probabilities
    return pred, proba, model.classes_

# -------------------------------------------------------
# 4. Streamlit UI
# -------------------------------------------------------
st.title("🧠 OCD Medication Class Prediction")
st.markdown(
    """
This app predicts the **likely medication class** (SSRI / SNRI / Benzodiazepine)
for an OCD patient based on clinical and demographic information.

> ⚠️ **Disclaimer:**  
> This tool is for **educational and demonstration purposes only** and is **not**
> intended
