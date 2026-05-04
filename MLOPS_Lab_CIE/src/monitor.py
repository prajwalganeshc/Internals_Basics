import pandas as pd
import json

# Load training data
train_df = pd.read_csv("data/training_data.csv")

# Load prediction logs
logs = []
with open("logs/predictions.jsonl", "r") as f:
    for line in f:
        logs.append(json.loads(line))

# Convert logs to DataFrame
live_df = pd.DataFrame([log["input"] for log in logs])

# Calculate means
train_mean_model = train_df["model_params_billions"].mean()
live_mean_model = live_df["model_params_billions"].mean()

train_mean_prompt = train_df["prompt_tokens"].mean()
live_mean_prompt = live_df["prompt_tokens"].mean()

print("Train mean model:", train_mean_model)
print("Live mean model:", live_mean_model)
print("Train mean prompt:", train_mean_prompt)
print("Live mean prompt:", live_mean_prompt)

# Calculate shifts
shift_model = abs(live_mean_model - train_mean_model)
shift_prompt = abs(live_mean_prompt - train_mean_prompt)

# Thresholds (given in question)
threshold_model = 19.26
threshold_prompt = 957.26

alerts = []

# Check drift for model_params_billions
if shift_model > threshold_model:
    alerts.append({
        "feature": "model_params_billions",
        "train_mean": float(train_mean_model),
        "live_mean": float(live_mean_model),
        "shift": float(shift_model),
        "threshold": threshold_model,
        "status": "ALERT"
    })

# Check drift for prompt_tokens
if shift_prompt > threshold_prompt:
    alerts.append({
        "feature": "prompt_tokens",
        "train_mean": float(train_mean_prompt),
        "live_mean": float(live_mean_prompt),
        "shift": float(shift_prompt),
        "threshold": threshold_prompt,
        "status": "ALERT"
    })

# Calculate mean prediction
mean_prediction = sum(log["prediction"] for log in logs) / len(logs)

# Final output
output = {
    "total_predictions": len(logs),
    "mean_prediction": float(mean_prediction),
    "drift_detected": len(alerts) > 0,
    "alerts": alerts
}

# Save result
with open("results/step4_s5.json", "w") as f:
    json.dump(output, f, indent=4)

print("✅ Monitoring completed!")