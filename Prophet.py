from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import pandas as pd
import pickle

# Load the pre-trained Prophet model (ensure prophet_model.pkl is in the same folder)
with open('prophet_model.pkl', 'rb') as f:
    model = pickle.load(f)

app = FastAPI()

# Input schema for prediction start date
class PredictionInput(BaseModel):
    start_date: str  # e.g. '2024-01-01'

# Output schema for each prediction day
class PredictionOutput(BaseModel):
    date: str
    predicted_crop_yield: float

@app.post("/predict", response_model=List[PredictionOutput])
async def predict_crop_yield(input_data: PredictionInput):
    # Prepare future dataframe for 3 months (approx 90 days)
    start = pd.to_datetime(input_data.start_date)
    future_dates = pd.date_range(start=start, periods=90, freq='D')
    future_df = pd.DataFrame({'ds': future_dates})

    # Use the loaded model to forecast
    forecast = model.predict(future_df)

    # Extract dates and predicted values
    results = []
    for _, row in forecast.iterrows():
        results.append({
            "date": row['ds'].strftime('%Y-%m-%d'),
            "predicted_crop_yield": float(row['yhat'])
        })

    return results
