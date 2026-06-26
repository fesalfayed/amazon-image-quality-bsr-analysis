# Deployment Instructions

This folder contains the FastAPI + Streamlit deployment for Amazon BSR Prediction (Submission #3).

## Files

- `main.py` - FastAPI backend server
- `app.py` - Streamlit frontend interface
- `model.pkl` - Trained XGBoost model (generated from notebook 05)
- `model_config.json` - Model configuration and metadata
- `deployment_env.yml` - Conda environment specification
- `sample_batch.csv` - Sample data for batch predictions

## Setup

### 1. Create Conda Environment

```bash
cd deployment
conda env create -f deployment_env.yml
conda activate amazon_deployment
```

### 2. Train and Save Model (if not already done)

```bash
# Run notebook 05 to generate model.pkl
cd ../notebooks
jupyter notebook 05_train_deployment_model.ipynb
# Execute all cells to generate deployment/model.pkl
```

### 3. Verify Model File

```bash
# From deployment folder
ls -lh model.pkl
# Should show model.pkl file (~1-5 MB)
```

## Running the Application

### Step 1: Start FastAPI Backend

Open a terminal and run:

```bash
conda activate amazon_deployment
cd deployment
uvicorn main:app --reload --port 8000
```

You should see:
```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Application startup complete.
```

**Test the API:**
- Open browser: http://localhost:8000 (welcome page)
- API docs: http://localhost:8000/docs (interactive Swagger UI)
- Health check: http://localhost:8000/health

### Step 2: Start Streamlit Frontend

Open a **second terminal** and run:

```bash
conda activate amazon_deployment
cd deployment
streamlit run app.py
```

Streamlit will automatically open in your browser at http://localhost:8501

## Using the Application

### Single Prediction Tab

1. Enter product features:
   - **Image Count**: Number of product photos (1-30)
   - **Clutter Score**: Visual clutter metric (-3 to 2, negative = cleaner)
   - **Edge Density**: Sharpness metric (0-0.05)
   - **White Background %**: Background percentage (0-1)
   - **Color Entropy**: Color diversity (0-1)
   - **Price**: Product price in USD
   - **5-Star Rating %**: Percentage of 5-star reviews (0-100)

2. Click **Predict BSR**

3. View results:
   - Predicted Best Seller Rank (#)
   - Performance tier classification
   - Interpretation message

### Batch Prediction Tab

1. **Download sample CSV template** (or prepare your own)

2. **Upload CSV** with required columns:
   ```
   image_count,clutter_score,edge_density,bg_white_pct,color_entropy,sd_price,sd_rating_pct_5
   ```

3. **Run Batch Prediction**

4. **View Results**:
   - Preview predictions
   - Summary statistics
   - Performance tier distribution
   - Download full results

## Example API Calls

### Single Prediction (curl)

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{
       "image_count": 18,
       "clutter_score": -1.5,
       "edge_density": 0.015,
       "bg_white_pct": 0.75,
       "color_entropy": 0.65,
       "sd_price": 29.99,
       "sd_rating_pct_5": 75.0
     }'
```

### Batch Prediction (Python)

```python
import requests
import json

data = [
    {
        "image_count": 18,
        "clutter_score": -1.5,
        "edge_density": 0.015,
        "bg_white_pct": 0.75,
        "color_entropy": 0.65,
        "sd_price": 29.99,
        "sd_rating_pct_5": 75.0
    },
    {
        "image_count": 24,
        "clutter_score": -2.0,
        "edge_density": 0.020,
        "bg_white_pct": 0.90,
        "color_entropy": 0.55,
        "sd_price": 49.99,
        "sd_rating_pct_5": 85.0
    }
]

response = requests.post(
    "http://localhost:8000/batch_predict",
    json=data
)

print(json.dumps(response.json(), indent=2))
```

## Troubleshooting

### Port Already in Use

If port 8000 or 8501 is already in use:

```bash
# For FastAPI (change port)
uvicorn main:app --reload --port 8001

# For Streamlit (change port)
streamlit run app.py --server.port 8502

# Update API_BASE in app.py if you change FastAPI port
```

### Model Not Found Error

```bash
# Make sure model.pkl exists
ls -lh deployment/model.pkl

# If missing, run notebook 05 to generate it
cd notebooks
jupyter notebook 05_train_deployment_model.ipynb
```

### Import Errors

```bash
# Recreate environment
conda env remove -n amazon_deployment
conda env create -f deployment_env.yml
conda activate amazon_deployment
```

## Performance

- **Single Prediction**: ~50-100ms per request
- **Batch Prediction**: ~10-20 predictions/second
- **Model Size**: ~1-5 MB
- **Memory Usage**: ~200-500 MB

## Notes

- Model predicts log-transformed BSR and back-transforms to original scale
- Lower BSR = Better sales rank (e.g., #1 is best-selling)
- Missing values in input are handled by median imputation
- All 7 features are required for predictions

## Team

CAP_3764_2025_Fall_Team_1
- Fesal Fayed
- Maksim Paklov

Fall 2025
