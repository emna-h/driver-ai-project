import pandas as pd
import numpy as np

def load_data(path='data/simulated_trip.csv'):
    return pd.read_csv(path)

def extract_features(df):
    # returns X (features) and y targets for both tasks
    feature_cols = ['mean_speed','max_speed','mean_accel','max_accel','harsh_brake','steering_var','over_speed_ratio','trip_duration']
    X = df[feature_cols].copy()
    # basic engineered features
    X['speed_variance'] = (df['max_speed'] - df['mean_speed']).abs()
    X['accel_ratio'] = df['max_accel'] / (df['mean_accel'].abs() + 1e-6)
    y_risk = df['risk_label']
    y_eco = df['fuel_consumed']  # regression target
    return X, y_risk, y_eco
