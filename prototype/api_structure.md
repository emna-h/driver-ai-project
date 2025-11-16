API endpoints (demo):
POST /predict/risk  -> body: features -> returns: {'risk_score': 0.42}
POST /predict/eco   -> body: features -> returns: {'fuel_pred_l': 3.4}
Use uvicorn: `uvicorn src.api_demo:app --reload --port 8000`
