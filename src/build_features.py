import pandas as pd
import sqlite3

apps = pd.read_csv("data/applications.csv", parse_dates=["application_date"])

# Sort by time
apps = apps.sort_values(["applicant_id", "application_date"])

def build_features(df):
    apps["total_apps_120d"] = (
    apps
    .set_index("application_date")
    .groupby("applicant_id")["loan_amount"]
    .rolling("120D")
    .count()
    .reset_index(level=0, drop=True)
    .values
)

    apps["avg_loan_150d"] = (
    apps
    .set_index("application_date")
    .groupby("applicant_id")["loan_amount"]
    .rolling("150D")
    .mean()
    .reset_index(level=0, drop=True)
    .values
)

    apps["rejected_90d"] = (
    apps
    .set_index("application_date")
    .groupby("applicant_id")["approved"]
    .apply(lambda x: (1 - x).rolling("90D").sum())
    .reset_index(level=0, drop=True)
    .values
)

    latest = df.groupby("applicant_id").last().reset_index()
    return latest[[
        "applicant_id",
        "total_apps_120d",
        "avg_loan_150d",
        "rejected_90d"
    ]]

features = build_features(apps)

# Merge labels
labels = pd.read_csv("data/labels.csv")
offline = features.merge(labels, on="applicant_id", how="inner")

# Save OFFLINE STORE
offline_path = "feature_store/offline_features.csv"
offline.to_csv(offline_path, index=False)

# Save ONLINE STORE (SQLite)
conn = sqlite3.connect("feature_store/online_store.db")
offline.drop(columns=["high_risk"]).to_sql(
    "applicant_features", conn, if_exists="replace", index=False
)

print("Feature store created!")
