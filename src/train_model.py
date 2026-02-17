import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score
import joblib
import os

EXPERIMENT_NAME = "loan_risk"
REGISTERED_MODEL_NAME = "loan_risk_model"

mlflow.set_experiment(EXPERIMENT_NAME)
client = MlflowClient()

data = pd.read_csv("feature_store/offline_features.csv")

X = data[["total_apps_120d", "avg_loan_150d", "rejected_90d"]]
y = data["high_risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

best_accuracy = -1
best_run_id = None

for C in [0.5, 2.0]:

    with mlflow.start_run() as run:

        model = LogisticRegression(C=C)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)

        # Log parameters
        mlflow.log_param("model_type", "LogisticRegression")
        mlflow.log_param("C", C)

        # Log metrics
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("precision", prec)
        mlflow.log_metric("recall", rec)

        # Save model locally
        os.makedirs("models", exist_ok=True)
        model_path = f"models/lr_C_{C}.joblib"
        joblib.dump(model, model_path)

        # Log artifacts
        mlflow.log_artifact(model_path)
        mlflow.log_artifact("feature_store/offline_features.csv")

        # Log MLflow model
        mlflow.sklearn.log_model(model, "model")

        # Track best run
        if acc > best_accuracy:
            best_accuracy = acc
            best_run_id = run.info.run_id

print(f"Best run ID: {best_run_id}")
print(f"Best accuracy: {best_accuracy}")

# =============================
# Register Best Model
# =============================

model_uri = f"runs:/{best_run_id}/model"

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=REGISTERED_MODEL_NAME
)

print(f"Registered model version: {registered_model.version}")

# =============================
# Assign Production Alias (MLflow 3.x)
# =============================

client.set_registered_model_alias(
    name=REGISTERED_MODEL_NAME,
    alias="Production",
    version=registered_model.version
)

print("✅ Best model promoted to Production (via alias).")
