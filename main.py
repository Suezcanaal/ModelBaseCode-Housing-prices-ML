from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import shap
import numpy as np

# 1. Initialize the App
app = FastAPI(title="Housing Price Predictor with SHAP")

# 2. Load the Model
# We load the "brain" we saved in the previous step
try:
    model = joblib.load('housing_model.pkl')
    # Initialize the SHAP explainer
    # TreeExplainer is best for Random Forest models
    explainer = shap.TreeExplainer(model)
except Exception as e:
    print(f"Error loading model: {e}")
    raise e

# 3. Define the Input Data Structure (Schema)
# This ensures the API only accepts valid data matching our training features
class HousingFeatures(BaseModel):
    MedInc: float      # Median Income
    HouseAge: float    # House Age
    AveRooms: float    # Average Rooms
    AveBedrms: float   # Average Bedrooms
    Population: float  # Population
    AveOccup: float    # Average Occupancy
    Latitude: float    # Latitude
    Longitude: float   # Longitude

# 4. Define the Prediction Endpoint
@app.post("/predict")
def predict_price(features: HousingFeatures):
    # Convert input data to a format the model understands (DataFrame)
    data_dict = features.dict()
    input_df = pd.DataFrame([data_dict])
    
    # A. Make Prediction
    prediction = model.predict(input_df)[0]
    
    # B. Calculate SHAP Values (The "Why")
    # This returns an array of values showing how much each feature contributed
    shap_values = explainer.shap_values(input_df)
    
    # Clean up format for JSON response
    # We map feature names to their impact score
    explanation = dict(zip(input_df.columns, shap_values[0].tolist()))
    
    # Return the result
    return {
        "predicted_price": prediction,
        "shap_explanation": explanation
    }

# 5. Root endpoint just to check if server is running
@app.get("/")
def read_root():
    return {"status": "Model is Online", "model": "RandomForest"}