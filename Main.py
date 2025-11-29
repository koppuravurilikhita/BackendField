from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import pandas as pd
import pickle
from fastapi.middleware.cors import CORSMiddleware

# Load CatBoost model
with open("catboost_crop_yield_model.pkl", "rb") as f:
    catboost_model = pickle.load(f)

# Load Prophet model
with open("prophet_model.pkl", "rb") as f:
    prophet_model = pickle.load(f)

app = FastAPI()

# CORS settings for your frontend
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# CatBoost input schema
class CropYieldInput(BaseModel):
    Crop_Type: str
    Soil_Type: str
    Soil_Quality: float
    Soil_pH: float
    Temperature: float
    Humidity: float
    Wind_Speed: float
    N: float
    P: float
    K: float

# Prophet input schema
class PredictionInput(BaseModel):
    start_date: str

# Prophet output schema
class PredictionOutput(BaseModel):
    date: str
    predicted_crop_yield: float

# CatBoost prediction endpoint
@app.post("/predict-catboost")
def predict_catboost(input_data: CropYieldInput):
    data_dict = input_data.dict()
    input_df = pd.DataFrame([data_dict])
    prediction = catboost_model.predict(input_df)[0]
    return {"predicted_crop_yield": float(prediction)}

# Prophet prediction endpoint
@app.post("/predict-prophet", response_model=List[PredictionOutput])
async def predict_prophet(input_data: PredictionInput):
    start = pd.to_datetime(input_data.start_date)
    future_dates = pd.date_range(start=start, periods=90, freq='D')
    future_df = pd.DataFrame({'ds': future_dates})

    forecast = prophet_model.predict(future_df)

    results = []
    for _, row in forecast.iterrows():
        results.append({
            "date": row['ds'].strftime('%Y-%m-%d'),
            "predicted_crop_yield": float(row['yhat'])
        })

    return results
