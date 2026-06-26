# Import FastAPI (main web framework) & HTTPException(return errors)
from fastapi import FastAPI, HTTPException
# Import HTMLResponse (return HTML from endpoints) and JSONResponse (return JSON from endpoints)
from fastapi.responses import HTMLResponse, JSONResponse
# Import BaseModel (defines data schemas for request bodies)
from pydantic import BaseModel
# Import List (type hint for lists of item)
from typing import List
# Load the trained model
import joblib

import numpy as np
import pandas as pd


# Run the app:
    # 1-Open a terminal
    # 2-Activate env (run in terminal: conda activate amazon_deployment)
    # 3-Set your working directory to the deployment folder (run in terminal: cd deployment/)
    # 4-Execute main.py (run in terminal: uvicorn main:app --reload --port 8000)



# -------------------------------------------------
# 1- Configuration
# -------------------------------------------------
# These MUST match the DataFrame column names used to train model.pkl
FEATURES = [
    "image_count",
    "clutter_score",
    "edge_density",
    "bg_white_pct",
    "color_entropy",
    "sd_price",
    "sd_rating_pct_5"
]

# -------------------------------------------------
# 2-Load trained model
# -------------------------------------------------
try:
    model = joblib.load("model.pkl")
    print("Model loaded successfully from model.pkl")
    print(f"Model expects {model.n_features_in_} features: {FEATURES}")
except Exception as e:
    print("ERROR: Could not load model.pkl:", e)
    model = None

# Initialize the FastAPI app by creating the web API server and defining metadata that appears in /docs.
app = FastAPI(
    title="Amazon Sales Prediction API",
    description="Predict Best Seller Rank (BSR) from image quality and pricing features. Team CAP_3764_2025_Fall_Team_1"
)

# -------------------------------------------------
# 3-Pydantic models (Define the data your API expects and returns)
# -------------------------------------------------
# Input schema for a single observation (defines JSON fields needed to make predictions, which FastAPI uses to validate incoming requests)
class InputData(BaseModel):
    image_count: float
    clutter_score: float
    edge_density: float
    bg_white_pct: float
    color_entropy: float
    sd_price: float
    sd_rating_pct_5: float

    class Config:
        json_schema_extra = {
            "example": {
                "image_count": 18.0,
                "clutter_score": -1.5,
                "edge_density": 0.015,
                "bg_white_pct": 0.75,
                "color_entropy": 0.65,
                "sd_price": 29.99,
                "sd_rating_pct_5": 75.0
            }
        }

# Output schema for health check
class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    features_count: int
    features: List[str]

# Output schema for single prediction
class PredictionResponse(BaseModel):
    predicted_bsr: float
    predicted_bsr_log: float
    interpretation: str

    class Config:
        json_schema_extra = {
            "example": {
                "predicted_bsr": 15420.5,
                "predicted_bsr_log": 9.6432,
                "interpretation": "This product is predicted to rank #15420 in its category (lower is better)"
            }
        }

# Output schema for each prediction in batch mode (each prediction will include the position in the input list and the predicted BSR)
class BatchPredictionItem(BaseModel):
    index: int
    predicted_bsr: float

# Output schema for the whole batch (defines the shape of the full response for /batch_predict)
class BatchPredictionOut(BaseModel):
    predictions: List[BatchPredictionItem]


# -------------------------------------------------
# 4-Endpoints
# -------------------------------------------------
# a-Root endpoint (returns a simple HTML welcome page)
@app.get("/")
async def main():
    content = """
    <body style="font-family: Arial, sans-serif; max-width: 800px; margin: 50px auto; padding: 20px;">
    <h1>🚀 Amazon Sales Prediction API</h1>
    <p>This API predicts <strong>Best Seller Rank (BSR)</strong> for Amazon products based on image quality and pricing features.</p>

    <h2>📊 Model Information</h2>
    <ul>
        <li><strong>Team:</strong> CAP_3764_2025_Fall_Team_1</li>
        <li><strong>Submission:</strong> #3 (Final Deployment)</li>
        <li><strong>Model:</strong> XGBoost Regression (log-transformed BSR)</li>
        <li><strong>Features:</strong> 7 visual and pricing metrics</li>
    </ul>

    <h2>🔗 Available Endpoints</h2>
    <ul>
        <li><strong>GET /health</strong> - Check API health status</li>
        <li><strong>POST /predict</strong> - Single product prediction</li>
        <li><strong>POST /batch_predict</strong> - Batch predictions from multiple products</li>
    </ul>

    <p>Navigate to <code><a href="/docs">/docs</a></code> to see the interactive API documentation and try it out!</p>
    </body>
    """
    return HTMLResponse(content)


# b-Health check (useful for monitoring and debugging deployment)
@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        model_loaded=model is not None,
        features_count=len(FEATURES),
        features=FEATURES
    )


# c-Single prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
async def predict(data: InputData):
    """
    Single-product BSR prediction.

    Returns predicted Best Seller Rank (lower = better sales).
    """
    if model is None:
        raise HTTPException(
            status_code=500,
            detail="Model not loaded. Please run notebook 05 to generate model.pkl first."
        )

    # Build DataFrame with the SAME column names as training
    X = pd.DataFrame(
        [
            {
                "image_count": data.image_count,
                "clutter_score": data.clutter_score,
                "edge_density": data.edge_density,
                "bg_white_pct": data.bg_white_pct,
                "color_entropy": data.color_entropy,
                "sd_price": data.sd_price,
                "sd_rating_pct_5": data.sd_rating_pct_5
            }
        ]
    )

    try:
        # Predict log(BSR) and transform back to original scale
        pred_log = model.predict(X)[0]
        pred_bsr = np.expm1(pred_log)  # Inverse of log1p
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {e}")

    return PredictionResponse(
        predicted_bsr=float(pred_bsr),
        predicted_bsr_log=float(pred_log),
        interpretation=f"This product is predicted to rank #{int(pred_bsr)} in its category (lower is better)"
    )


# d-Batch prediction endpoint
@app.post("/batch_predict", response_model=BatchPredictionOut)
async def batch_predict(items: List[InputData]):
    """
    Batch prediction: receive a list of InputData and return BSR predictions.
    """
    if model is None:
        raise HTTPException(
            status_code=500,
            detail="Model not loaded. Please run notebook 05 to generate model.pkl first."
        )

    if not items:
        raise HTTPException(status_code=400, detail="Empty input list")

    # Build DataFrame with correct column names
    records = []
    for it in items:
        records.append(
            {
                "image_count": it.image_count,
                "clutter_score": it.clutter_score,
                "edge_density": it.edge_density,
                "bg_white_pct": it.bg_white_pct,
                "color_entropy": it.color_entropy,
                "sd_price": it.sd_price,
                "sd_rating_pct_5": it.sd_rating_pct_5
            }
        )

    X = pd.DataFrame(records)

    try:
        # Predict and transform back
        preds_log = model.predict(X)
        preds_bsr = np.expm1(preds_log)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Batch prediction failed: {e}")

    preds = [
        BatchPredictionItem(index=i, predicted_bsr=float(p))
        for i, p in enumerate(preds_bsr)
    ]
    return BatchPredictionOut(predictions=preds)
