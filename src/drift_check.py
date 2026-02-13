import pandas as pd
from scipy.stats import ks_2samp

offline = pd.read_csv("feature_store/offline_features.csv")
live = pd.read_csv("data/live_applications.csv")

# Simple live features (approximation)
live_features = live.groupby("applicant_id").agg(
    total_apps_120d=("application_date","count"),
    avg_loan_150d=("loan_amount","mean"),
    rejected_90d=("approved", lambda x: (1-x).sum())
).reset_index()

drift = False

for col in ["total_apps_120d","avg_loan_150d","rejected_90d"]:
    stat, p = ks_2samp(offline[col], live_features[col])
    if p < 0.05:
        drift = True
        print(f"Drift detected in {col}")

if drift:
    print("🚨 DRIFT DETECTED")
else:
    print("No significant drift")
