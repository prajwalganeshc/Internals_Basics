from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import json
import os
from datetime import datetime

# Load model
model = joblib.load("models/best_model.pkl")

app = FastAPI()

# Input validation
class InputData(BaseModel):
    model_params_billions: float = Field(..., ge=1, le=200)
    prompt_tokens: int = Field(..., ge=100, le=10000)
    batch_size: int = Field(..., ge=1, le=32)
    gpu_memory_gb: int = Field(..., ge=16, le=80)

# Health check
@app.get("/heartbeat")
def heartbeat():
    return {"status": "operational", "service": "TokenCost API"}

# Prediction endpoint
@app.post("/infer")
def infer(data: InputData):
    input_data = [[
        data.model_params_billions,
        data.prompt_tokens,
        data.batch_size,
        data.gpu_memory_gb
    ]]

    prediction = model.predict(input_data)[0]

    # Logging
    os.makedirs("logs", exist_ok=True)

    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "input": data.dict(),
        "prediction": float(prediction)
    }

    with open("logs/predictions.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return {"prediction": float(prediction)}