import pandas as pd
import mlflow
import json
import os
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error

# MLflow fix
mlflow.set_tracking_uri("file:./mlruns")

# Load data
df = pd.read_csv("data/training_data.csv")

X = df.drop("tokens_per_second", axis=1)
y = df["tokens_per_second"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# SVR parameter grid
param_grid = {
    "C": [0.1, 1, 10],
    "epsilon": [0.1, 0.2, 0.5],
    "kernel": ["rbf", "linear"]
}

total_trials = len(param_grid["C"]) * len(param_grid["epsilon"]) * len(param_grid["kernel"])

mlflow.set_experiment("tokencost-tokens-per-second")

# Parent run
with mlflow.start_run(run_name="tuning-tokencost"):

    grid = GridSearchCV(
        SVR(),
        param_grid,
        cv=3,
        scoring="neg_mean_squared_error"
    )

    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, "models/best_model.pkl")

    # Evaluate on test set
    preds = best_model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    # Log best params
    mlflow.log_params(grid.best_params_)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("rmse", rmse)

# Save JSON
output = {
    "search_type": "grid",
    "n_folds": 3,
    "total_trials": total_trials,
    "best_params": grid.best_params_,
    "best_mae": float(mae),
    "best_cv_mae": float(-grid.best_score_),
    "parent_run_name": "tuning-tokencost"
}

os.makedirs("results", exist_ok=True)

with open("results/step2_s2.json", "w") as f:
    json.dump(output, f, indent=4)

print("✅ Task 2 completed!")