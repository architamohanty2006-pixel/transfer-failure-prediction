from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib

# =====================================
# 1. INITIALIZE FASTAPI
# =====================================

app = FastAPI(
    title="Transfer Failure Prediction API",
    description="ML-powered transfer failure prediction system",
    version="1.0"
)


# =====================================
# 2. LOAD TRAINED MODEL
# =====================================

artifacts = joblib.load("model_artifacts.joblib")

model = artifacts["model"]
calibrator = artifacts["calibrator"]
feature_columns = artifacts["feature_columns"]

print("Model loaded successfully!")


# =====================================
# 3. DEFINE INPUT STRUCTURE
# =====================================

class TransferInput(BaseModel):

    tenant_id: str
    file_type: str
    size_mb: float
    protocol: str
    source: str
    region: str

    job_start_ts: str

    hour_of_day: int
    day_of_week: int

    concurrent_jobs: float
    queue_depth: float
    dest_latency_ms: float
    chunk_size_mb: float

    quota_warning: float


# =====================================
# 4. HEALTH CHECK
# =====================================

@app.get("/")
def home():

    return {
        "message": "Transfer Failure Prediction API is running!"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "calibrator_loaded": calibrator is not None
    }


# =====================================
# 5. PREDICTION ENDPOINT
# =====================================

@app.post("/predict")
def predict(data: TransferInput):

    try:

        # Convert input into dictionary
        input_data = data.model_dump()

        # Convert timestamp into Unix seconds
        timestamp = pd.to_datetime(
            input_data["job_start_ts"],
            utc=True
        )

        input_data["job_start_ts"] = (
            timestamp.timestamp()
        )

        # Create DataFrame
        input_df = pd.DataFrame(
            [input_data],
            columns=feature_columns
        )

        # Raw prediction
        raw_probability = model.predict_proba(
            input_df
        )[0, 1]

        # Apply Platt scaling
        eps = 1e-6

        clipped_probability = np.clip(
            raw_probability,
            eps,
            1 - eps
        )

        logit = np.log(
            clipped_probability /
            (1 - clipped_probability)
        )

        calibrated_probability = calibrator.predict_proba(
            np.array([[logit]])
        )[0, 1]

        # =================================
        # COST-BASED DECISION
        # =================================

        MISS_COST = 20
        FALSE_ALARM_COST = 2
        REVIEW_COST = 4

        ok_cost = MISS_COST * calibrated_probability

        alert_cost = (
            FALSE_ALARM_COST *
            (1 - calibrated_probability)
        )

        review_cost = REVIEW_COST

        costs = [
            ok_cost,
            alert_cost,
            review_cost
        ]

        decisions = [
            "OK",
            "ALERT",
            "REVIEW"
        ]

        decision = decisions[np.argmin(costs)]

        # =================================
        # RETURN RESPONSE
        # =================================

        return {

            "raw_failure_probability": round(
                float(raw_probability), 5
            ),

            "failure_probability": round(
                float(calibrated_probability), 5
            ),

            "failure_percentage": round(
                float(calibrated_probability * 100), 2
            ),

            "decision": decision,

            "expected_cost": round(
                float(min(costs)), 4
            )

        }

    except Exception as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )