import sqlite3
import pandas as pd
import mlflow.sklearn


def predict(applicant_id):

    # 1️⃣ Fetch features from SQLite
    conn = sqlite3.connect("feature_store/online_store.db")

    df = pd.read_sql(
        f"""
        SELECT * FROM applicant_features
        WHERE applicant_id = '{applicant_id}'
        """,
        conn
    )

    if df.empty:
        print("Applicant not found.")
        return

    # 2️⃣ Load Production model (sklearn flavor)
    model = mlflow.sklearn.load_model(
        "models:/loan_risk_model@Production"
    )

    # 3️⃣ Predict
    features = df.drop(columns=["applicant_id"])

    proba = model.predict_proba(features)[0][1]
    pred = "high risk" if proba > 0.5 else "low risk"

    print(f"Prediction for {applicant_id}: {pred}")
    print(f"Probability of default: {round(proba, 3)}")


# Call function
predict("A001")

