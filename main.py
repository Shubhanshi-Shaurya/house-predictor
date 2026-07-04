from fastapi import FastAPI
import joblib
from pydantic import BaseModel
import numpy as np

app=FastAPI(title="Cailifornia House Price Predictor")

model=joblib.load("housing_model.pkl")

# Feature names: ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude']

class HousingFeatures(BaseModel):
    MedInc:float
    HouseAge:float
    AveRooms:float
    AveBedrms:float
    Population:float
    AveOccup:float
    Latitude:float
    Longitude:float

@app.post("/predict", tags=["Predictions"])
async def predict_price(features: HousingFeatures):
    data = np.array([[
        features.MedInc,
        features.HouseAge,
        features.AveRooms,
        features.AveBedrms,
        features.Population,
        features.AveOccup,
        features.Latitude,
        features.Longitude
    ]])

    prediction = model.predict(data)[0]

    return {"predicted_median_value": f"${prediction * 100000:.2f}"}

@app.get("/", tags=["General"])
async def read_root():
    return {"message": "Welcome to the California Housing Price Predictor API!"} 

