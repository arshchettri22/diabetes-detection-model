"""
PIDD Diabetes Risk Assessment Prototype
---------------------------------------
Run:
    pip install streamlit pandas numpy scikit-learn joblib
    streamlit run diabetes_app.py

Data:
- Place a PIDD CSV named diabetes.csv beside this file, OR
- Allow the app to fetch OpenML dataset ID 37 (internet required).

Expected predictors:
Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin,
BMI, DiabetesPedigreeFunction, Age
Target: Outcome (0/1) or class (tested_negative/tested_positive).

CLINICAL SAFETY:
Research/education prototype only. Not validated for diagnosis or treatment.
PIDD represents a restricted historical cohort (Pima Indian women aged 21+).
Do not use its probability as an individual's clinical probability.
"""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", category=FutureWarning)

APP_DIR = Path(__file__).resolve().parent
CSV_PATH = APP_DIR / "diabetes.csv"
MODEL_PATH = APP_DIR / "pidd_diabetes_model.joblib"

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

# In PIDD, zero is not physiologically plausible for these measurements;
# treat it as missing rather than as a real measurement.
ZERO_AS_MISSING = [
    "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"
]

ALIASES = {
    "preg": "Pregnancies",
    "pregnancies": "Pregnancies",
    "plas": "Glucose",
    "glucose": "Glucose",
    "glucoseplasma": "Glucose",
    "pres": "BloodPressure",
    "pressure": "BloodPressure",
    "bloodpressure": "BloodPressure",
    "bp": "BloodPressure",
    "skin": "SkinThickness",
    "skinthickness": "SkinThickness",
    "triceps": "SkinThickness",
    "insu": "Insulin",
    "insulin": "Insulin",
    "mass": "BMI",
    "bmi": "BMI",
    "diabetespedigreefunction": "DiabetesPedigreeFunction",
    "pedigree": "DiabetesPedigreeFunction",
    "pedi": "DiabetesPedigreeFunction",
    "age": "Age",
    "outcome": "Outcome",
    "class": "Outcome",
    "diabetes": "Outcome",
}


def normalize_column_name(name):
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def load_pidd():
    """Load local CSV first; otherwise fetch the public OpenML PIDD (ID 37)."""
    if CSV_PATH.exists():
        raw = pd.read_csv(CSV_PATH)
        source = str(CSV_PATH.name)
    else:
        from sklearn.datasets import fetch_openml
        bunch = fetch_openml(data_id=37, as_frame=True, parser="auto")
        raw = bunch.frame.copy()
        source = "OpenML dataset 37 (Pima Indians Diabetes)"

    rename = {}
    for col in raw.columns:
        key = normalize_column_name(col)
        if key in ALIASES:
            rename[col] = ALIASES[key]
    raw = raw.rename(columns=rename)

    missing = [c for c in FEATURES + ["Outcome"] if c not in raw.columns]
    if missing:
        raise ValueError(
            "Dataset columns not recognized. Missing: "
            + ", ".join(missing)
            + ". Expected the eight PIDD predictors and Outcome."
        )

    data = raw[FEATURES + ["Outcome"]].copy()
    for col in FEATURES:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    # Normalize target values from common PIDD representations.
    target = data["Outcome"]
    if pd.api.types.is_numeric_dtype(target):
        data["Outcome"] = pd.to_numeric(target, errors="coerce")
    else:
        target_text = target.astype(str).str.strip().str.lower()
        mapping = {
            "tested_positive": 1, "positive": 1, "yes": 1, "true": 1, "1": 1,
            "tested_negative": 0, "negative": 0, "no": 0, "false": 0, "0": 0,
        }
        data["Outcome"] = target_text.map(mapping)

    data = data.dropna(subset=["Outcome"])
    data["Outcome"] = data["Outcome"].astype(int)
    data = data[data["Outcome"].isin([0, 1])]

    for col in ZERO_AS_MISSING:
        data.loc[data[col] == 0, col] = np.nan

    if data.empty or data["Outcome"].nunique() != 2:
        raise ValueError("Dataset must contain both outcome classes (0 and 1).")

    return data, source


@st.cache_resource
def train_model():
    data, source = load_pidd()
    X = data[FEATURES]
    y = data["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Median imputation is fitted only on training data to avoid leakage.
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", SimpleImputer(strategy="median"), FEATURES)
        ],
        remainder="drop",
    )

    model = Pipeline(
        steps=[
            ("preprocess", preprocessing),
            ("classifier", RandomForestClassifier(
                n_estimators=400,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            )),
        ]
    )
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.50).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "confusion": confusion_matrix(y_test, predictions),
        "report": classification_report(
            y_test, predictions, target_names=["No diabetes", "Diabetes"],
            zero_division=0
        ),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "prevalence": float(y.mean()),
    }

    joblib.dump(
        {"model": model, "features": FEATURES, "source": source},
        MODEL_PATH,
    )
    return model, metrics, source, len(data)


def validate_patient(values):
    """Basic data-entry checks; these are not diagnostic reference ranges."""
    problems = []
    bounds = {
        "Pregnancies": (0, 30),
        "Glucose": (1, 500),
        "BloodPressure": (1, 300),
        "SkinThickness": (0, 150),
        "Insulin": (0, 3000),
        "BMI": (1, 100),
        "DiabetesPedigreeFunction": (0, 10),
        "Age": (1, 120),
    }
    for name, value in values.items():
        low, high = bounds[name]
        if not np.isfinite(value) or value < low or value > high:
            problems.append(f"{name} must be between {low} and {high}.")
    return problems


def main():
    st.set_page_config(
        page_title="Diabetes Risk Assessment | PIDD",
        page_icon="🩺",
        layout="wide",
    )
    st.title("🩺 Diabetes Risk Assessment")
    st.caption("Machine-learning research prototype based on the Pima Indians Diabetes Database")

    st.warning(
        "NOT FOR CLINICAL DECISION-MAKING. This prototype is not a diagnostic "
        "device and has not been externally validated. Do not use it to rule "
        "diabetes in or out, delay testing, or determine treatment."
    )

    try:
        model, metrics, source, row_count = train_model()
    except Exception as exc:
        st.error(f"Could not load/train the PIDD model: {exc}")
        st.info(
            "Check your internet connection for OpenML access, or place a "
            "PIDD CSV named diabetes.csv in the same folder as this script."
        )
        st.stop()

    with st.expander("Model information and evaluation", expanded=False):
        st.write(f"**Dataset source:** {source}")
        st.write(f"**Usable records:** {row_count}")
        st.write(
            f"**Evaluation split:** {metrics['n_train']} training / "
            f"{metrics['n_test']} test records (stratified 80/20 split)"
        )
        st.caption(
            "These are internal hold-out results from one split, not evidence "
            "of clinical performance or generalizability."
        )
        cols = st.columns(5)
        for col, label, key in zip(
            cols,
            ["Accuracy", "Precision", "Recall / sensitivity", "F1 score", "ROC-AUC"],
            ["accuracy", "precision", "recall", "f1", "roc_auc"],
        ):
            col.metric(label, f"{metrics[key]:.3f}")

        st.write("**Confusion matrix** (rows = actual, columns = predicted)")
        st.dataframe(
            pd.DataFrame(
                metrics["confusion"],
                index=["Actual negative", "Actual positive"],
                columns=["Predicted negative", "Predicted positive"],
            ),
            use_container_width=True,
        )
        st.text("Classification report\n" + metrics["report"])

    st.subheader("Patient measurements")
    st.caption(
        "Enter measurements in the units shown. Glucose is the PIDD 2-hour "
        "oral glucose tolerance test value (mg/dL), not a random glucose value."
    )

    with st.form("patient_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            pregnancies = st.number_input("Pregnancies (count)", 0, 30, 1)
            glucose = st.number_input("2-hour glucose (mg/dL)", 1.0, 500.0, 120.0)
        with c2:
            bp = st.number_input("Diastolic BP (mmHg)", 1.0, 300.0, 70.0)
            skin = st.number_input("Triceps skinfold (mm)", 0.0, 150.0, 20.0)
        with c3:
            insulin = st.number_input("2-hour insulin (µU/mL)", 0.0, 3000.0, 80.0)
            bmi = st.number_input("BMI (kg/m²)", 1.0, 100.0, 25.0)
        with c4:
            pedigree = st.number_input(
                "Diabetes pedigree function", 0.0, 10.0, 0.5, format="%.3f"
            )
            age = st.number_input("Age (years)", 1, 120, 35)

        submitted = st.form_submit_button(
            "Assess patient", type="primary", use_container_width=True
        )

    if submitted:
        patient = {
            "Pregnancies": float(pregnancies),
            "Glucose": float(glucose),
            "BloodPressure": float(bp),
            "SkinThickness": float(skin),
            "Insulin": float(insulin),
            "BMI": float(bmi),
            "DiabetesPedigreeFunction": float(pedigree),
            "Age": float(age),
        }
        issues = validate_patient(patient)
        if issues:
            for issue in issues:
                st.error(issue)
            st.stop()

        patient_df = pd.DataFrame([patient], columns=FEATURES)
        risk = float(model.predict_proba(patient_df)[0, 1])
        predicted_class = int(risk >= 0.50)

        st.subheader("Model output")
        left, right = st.columns(2)
        left.metric("Model-estimated positive-class score", f"{risk * 100:.1f}%")
        right.metric("Model class at 0.50 threshold",
                     "Positive" if predicted_class else "Negative")

        if risk >= 0.50:
            st.error(
                "The model classified this record as positive. This is not a "
                "diagnosis; arrange appropriate clinician-led assessment and "
                "standard laboratory testing."
            )
        else:
            st.info(
                "The model classified this record as negative. A negative "
                "model result does not exclude diabetes or prediabetes. "
                "Testing may still be indicated based on clinical assessment."
            )

        st.write("**Entered measurements**")
        st.dataframe(patient_df, use_container_width=True)

        st.caption(
            "The score is an output of a model trained on a narrow historical "
            "dataset. It is not calibrated for this patient, is not a validated "
            "absolute probability, and must not be interpreted as a clinical "
            "risk category."
        )

        report = (
            "PIDD Diabetes Risk Assessment — RESEARCH PROTOTYPE ONLY\n"
            f"Model score: {risk * 100:.1f}% (not a clinical probability)\n"
            f"Model class at threshold 0.50: {predicted_class}\n\n"
            "Measurements:\n"
            + patient_df.to_string(index=False)
            + "\n\nNot a diagnosis. Confirm with appropriate clinical testing."
        )
        st.download_button(
            "Download assessment summary",
            data=report,
            file_name="pidd_assessment_summary.txt",
            mime="text/plain",
        )

    st.divider()
    st.caption(
        "PIDD limitation: the source cohort consists of Pima Indian women "
        "aged 21 years and older. Performance and fairness in other populations, "
        "men, younger people, and contemporary clinical settings are unknown."
    )


if __name__ == "__main__":
    main()
