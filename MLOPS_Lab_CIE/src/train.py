import pandas as pd
import mlflow
import json
import os

mlflow.set_tracking_uri("file:./mlruns")

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
import numpy as np

# Ensure results folder exists
os.makedirs("results", exist_ok=True)

# Load data
df = pd.read_csv("data/training_data.csv")

X = df.drop("tokens_per_second", axis=1)
y = df["tokens_per_second"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Set MLflow experiment
mlflow.set_experiment("tokencost-tokens-per-second")

results = []

models = {
    "SVR": SVR(),
    "RandomForest": RandomForestRegressor(random_state=42)
}

best_rmse = float("inf")
best_model_name = ""

for name, model in models.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))

        # Log parameters
        for key, value in model.get_params().items():
            mlflow.log_param(key, value)

        # Log metrics
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)

        # Tag
        mlflow.set_tag("team", "ml_engineering")

        results.append({
            "name": name,
            "mae": float(mae),
            "rmse": float(rmse)
        })

        if rmse < best_rmse:
            best_rmse = rmse
            best_model_name = name

# Save results JSON
output = {
    "experiment_name": "tokencost-tokens-per-second",
    "models": results,
    "best_model": best_model_name,
    "best_metric_name": "rmse",
    "best_metric_value": float(best_rmse)
}

with open("results/step1_s1.json", "w") as f:
    json.dump(output, f, indent=4)

print("✅ Task 1 completed!")
