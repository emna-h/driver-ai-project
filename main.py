from src.preprocessing.features import load_data, extract_features
import joblib, os
from src.models.behavior_model import train_and_save_model as train_behavior
from src.models.eco_model import train_and_save_model as train_eco

def ensure_models():
    os.makedirs('src/models', exist_ok=True)
    if not os.path.exists('src/models/behavior_model.joblib'):
        print('Training behavior model...')
        train_behavior()
    if not os.path.exists('src/models/eco_model.joblib'):
        print('Training eco model...')
        train_eco()

def run_pipeline():
    ensure_models()
    df = load_data()
    X, y_risk, y_eco = extract_features(df)
    model_b = joblib.load('src/models/behavior_model.joblib')
    model_e = joblib.load('src/models/eco_model.joblib')

    X_demo = X.iloc[:5]
    risk_probs = model_b.predict_proba(X_demo)[:,1]
    eco_pred = model_e.predict(X_demo)

    for i,(rp,ep) in enumerate(zip(risk_probs, eco_pred)):
        print(f'Trip {i}: risk_score={rp*100:.1f} , fuel_pred={ep:.2f} L')
        if rp > 0.6:
            print('  -> ALERT: behavior risk high')
        if ep > X["trip_duration"].mean() * 0.1:
            print('  -> ECO ALERT: high fuel use')

if __name__ == '__main__':
    run_pipeline()
