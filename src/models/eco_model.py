import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.preprocessing.features import load_data, extract_features
import numpy as np

def train_and_save_model(out_path='src/models/eco_model.joblib'):
    df = load_data()
    X, _, y_eco = extract_features(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y_eco, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print('MAE:', mean_absolute_error(y_test, y_pred))
    print('RMSE:', np.sqrt(mean_squared_error(y_test, y_pred)))
    print('R2:', r2_score(y_test, y_pred))
    joblib.dump(model, out_path)
    print('Saved eco model to', out_path)

if __name__ == '__main__':
    train_and_save_model()
