from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
from src.configuration.hf_connection import get_model
import pandas as pd

model=get_model()
if model is None:
    raise RuntimeError('not pkl file found')

app=FastAPI()

class UserInput(BaseModel):
  load_id: str
  pickup: str
  delivery: str
  pickup_lat: float
  pickup_lon: float
  delivery_lat: float
  delivery_lon: float
  distance: float
  equipment: str
  weight: float
  date: str
  market_index: float
  quote_signal: float
  posted_rate: float

@app.post('/predict')
def predict_freight_rate(data:UserInput):
   df=pd.DataFrame([data.model_dump()])
   prediction=model.predict(df)
   return{f'prediction is:{prediction[0]}'}