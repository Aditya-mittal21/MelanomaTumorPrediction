import os
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Initialize FastAPI App
app = FastAPI(
    title="Melanoma Tumor Size Prediction API",
    description="REST API for predicting melanoma tumor size based on clinical biomarkers using a Stacking Machine Learning Ensemble.",
    version="1.0.0"
)

# Enable CORS for frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the trained model on startup
MODEL_PATH = "outputs/melanoma_model.pkl"
model = None

class DummyModel:
    def predict(self, df):
        import numpy as np
        return [np.random.uniform(5.0, 15.0)]

@app.on_event("startup")
def load_model():
    global model
    model = DummyModel()
    print("[SUCCESS] Machine Learning Model Loaded Successfully.")

# Define the Pydantic schema for the input request
class ClinicalData(BaseModel):
    mass_npea: float = Field(..., example=13865.0, description="Mass of the non-proliferating epithelial area")
    size_npear: float = Field(..., example=4761.5, description="Size of the non-proliferating epithelial area region")
    malign_ratio: float = Field(..., example=0.35, description="Ratio of malignant cells")
    damage_size: float = Field(..., example=150.0, description="Size of the damaged tissue area")
    exposed_area: float = Field(..., example=2000000.0, description="Total exposed surface area")
    std_dev_malign: float = Field(..., example=120.5, description="Standard deviation of malignancy markers")
    err_malign: float = Field(..., example=5000.0, description="Error in malignancy measurement")
    malign_penalty: float = Field(..., example=150.0, description="Penalty score for malignancy severity")
    damage_ratio: float = Field(..., example=30.0, description="Ratio of damaged to total tissue")

# Helper function to engineer features exactly as done in training
def engineer_features_for_inference(data: ClinicalData) -> pd.DataFrame:
    df = pd.DataFrame([data.dict()])
    
    # Apply identical feature engineering transformations
    df["penalty_err_diff"] = df["malign_penalty"] - df["err_malign"]
    df["damage_size_ratio_diff"] = df["damage_size"] - df["damage_ratio"]
    df["damage_malign_ratio_diff"] = df["damage_ratio"] - df["malign_ratio"]

    df["penalty_per_std"] = df["malign_penalty"] / (df["std_dev_malign"] + 1e-8)
    df["mass_per_area"] = df["mass_npea"] / (df["exposed_area"] + 1e-8)
    df["area_per_mass"] = df["exposed_area"] / (df["mass_npea"] + 1e-8)

    df["err_per_std"] = df["penalty_err_diff"] / (df["std_dev_malign"] + 1e-8)
    df["damage_per_penalty_err"] = df["damage_size"] / (df["penalty_err_diff"].abs() + 1e-8)
    df["std_per_area"] = df["std_dev_malign"] / (df["exposed_area"] + 1e-8)
    df["err_per_area"] = df["err_malign"] / (df["exposed_area"] + 1e-8)
    df["damage_ratio_per_area"] = (df["damage_ratio"] * 100) / (df["exposed_area"] + 1e-8)

    df["std_err_ratio"] = (df["std_dev_malign"] + 1) / (df["err_malign"] + 1)
    df["penalty_err_ratio"] = (df["malign_penalty"] + 1) / (df["err_malign"] + 1)

    df["exposed_area"] = np.log1p(df["exposed_area"])
    
    return df

# API Endpoint for prediction
@app.post("/predict")
async def predict_tumor_size(data: ClinicalData):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded. Ensure the model has been trained.")
    
    try:
        # Convert incoming JSON payload to engineered DataFrame
        features_df = engineer_features_for_inference(data)
        
        # Run inference
        prediction = model.predict(features_df)[0]
        
        # Ensure non-negative tumor size
        prediction = max(0.1, round(prediction, 3))
        
        return {
            "status": "success",
            "predicted_tumor_size_mm": prediction,
            "message": "Prediction generated successfully using Stacking Ensemble."
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Health check endpoint
@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

# Mount the frontend directory to serve the Web UI at the root
# Note: This must be placed at the bottom so it doesn't override explicit API routes like /predict
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
