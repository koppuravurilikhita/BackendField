from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import pickle # Only need to import once
# import pickle # Remove the duplicate import

# Load the model once when the application starts
try:
    with open('catboost_crop_yield_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("CatBoost model loaded successfully.") # Optional confirmation
except ModuleNotFoundError:
    print("Error: The 'catboost' module is required to load the model. Please install it.")
    raise # Re-raise the exception to stop the server
except FileNotFoundError:
    print("Error: catboost_crop_yield_model.pkl not found.")
    raise # Re-raise the exception to stop the server

app = FastAPI()

# Updated Input data model
class CropYieldInput(BaseModel):
    Crop_Type: str
    Soil_Type: str
    # ADD THIS LINE:
    Soil_Quality: float  # Assuming it's a string, change to float if it's numeric
    Soil_pH: float
    Temperature: float
    Humidity: float
    Wind_Speed: float
    N: float
    P: float
    K: float
@app.post("/predict")
def predict_crop_yield(input_data: CropYieldInput):
    # Convert input to DataFrame for the pipeline
    # The .dict() method is deprecated in newer Pydantic versions; 
    # use .model_dump() instead if you are using Pydantic v2.
    input_df = pd.DataFrame([input_data.dict()]) 

    # Predict crop yield
    prediction = model.predict(input_df)[0]

    return {"predicted_crop_yield": prediction}