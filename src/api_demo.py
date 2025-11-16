from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title='Driver-AI API - Demo')

# load models once
try:
    model_b = joblib.load('src/models/behavior_model.joblib')
    model_e = joblib.load('src/models/eco_model.joblib')
except:
    model_b = None
    model_e = None

class Features(BaseModel):
    mean_speed: float
    max_speed: float
    mean_accel: float
    max_accel: float
    harsh_brake: int
    steering_var: float
    over_speed_ratio: float
    trip_duration: float

def to_array(f: Features):
    return np.array([
        f.mean_speed, f.max_speed, f.mean_accel, f.max_accel,
        f.harsh_brake, f.steering_var, f.over_speed_ratio, f.trip_duration,
        abs(f.max_speed - f.mean_speed),
        f.max_accel / (abs(f.mean_accel)+1e-6)
    ]).reshape(1,-1)

@app.post('/predict/risk')
def predict_risk(f: Features):
    if model_b is None:
        return {'error': 'model not trained yet'}
    arr = to_array(f)
    p = model_b.predict_proba(arr)[0,1]
    return {'risk_score': float(p)}

@app.post('/predict/eco')
def predict_eco(f: Features):
    if model_e is None:
        return {'error': 'model not trained yet'}
    arr = to_array(f)
    p = model_e.predict(arr)[0]
    return {'fuel_pred_l': float(p)}
