import requests
import pandas as pd
import time

URL = "http://127.0.0.1:8000/infer"

# Load datasets
train_df = pd.read_csv("data/training_data.csv")
new_df = pd.read_csv("data/new_data.csv")

# Send 40 normal requests
for i in range(40):
    row = train_df.sample().iloc[0]

    payload = {
        "model_params_billions": float(row["model_params_billions"]),
        "prompt_tokens": int(row["prompt_tokens"]),
        "batch_size": int(row["batch_size"]),
        "gpu_memory_gb": int(row["gpu_memory_gb"])
    }

    requests.post(URL, json=payload)
    time.sleep(0.1)

# Send 10 drifted requests
# Send 10 drifted requests (FORCED DRIFT)
for i in range(10):
    payload = {
        "model_params_billions": 120 + i * 2,  # very high
        "prompt_tokens": 7000 + i * 200,   # very high
        "batch_size": 25,
        "gpu_memory_gb": 70
    }

    requests.post(URL, json=payload)
    time.sleep(0.1)

print("✅ Traffic simulation complete!")