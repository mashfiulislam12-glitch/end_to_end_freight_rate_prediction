from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from src.configuration.hf_connection import get_model
import pandas as pd

model=get_model()
if model is None:
    raise RuntimeError('not pkl file found')

app=FastAPI()
INDEX_FILE = Path(__file__).resolve().parent / "template" / "index.html"

@app.get("/", include_in_schema=False)
def home():
   return FileResponse(INDEX_FILE)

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

@app.post('/predict')
def predict_freight_rate(data:UserInput):
   df=pd.DataFrame([data.model_dump()])
   prediction=model.predict(df)
   return {"prediction": float(prediction[0])}
