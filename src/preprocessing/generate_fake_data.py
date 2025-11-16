import numpy as np
import pandas as pd
import os

os.makedirs('data', exist_ok=True)

N = 1000  # number of timesteps / aggregated windows
np.random.seed(42)
mean_speed = np.random.normal(60, 10, N).clip(0,200)
max_speed = mean_speed + np.random.normal(10,5,N)
mean_accel = np.random.normal(0.2, 0.5, N)
max_accel = np.abs(np.random.normal(1.5, 1.0, N))
harsh_brake = (np.random.rand(N) < 0.1).astype(int)
steering_var = np.abs(np.random.normal(0.05, 0.02, N))
over_speed_ratio = np.clip((max_speed - 80) / 100, 0, 1)
trip_duration = np.random.uniform(60, 3600, N)  # seconds
fuel_consumed = (mean_speed * trip_duration / 3600) * np.random.uniform(0.06,0.12,N)  # litres approximated

risk_label = ((harsh_brake==1) | (over_speed_ratio>0.2) | (max_accel>2.5)).astype(int)
eco_label = (fuel_consumed > np.percentile(fuel_consumed, 75)).astype(int)

df = pd.DataFrame({
    'mean_speed': mean_speed,
    'max_speed': max_speed,
    'mean_accel': mean_accel,
    'max_accel': max_accel,
    'harsh_brake': harsh_brake,
    'steering_var': steering_var,
    'over_speed_ratio': over_speed_ratio,
    'trip_duration': trip_duration,
    'fuel_consumed': fuel_consumed,
    'risk_label': risk_label,
    'eco_label': eco_label
})

df.to_csv('data/simulated_trip.csv', index=False)
print('Wrote data/simulated_trip.csv with', len(df), 'rows')
