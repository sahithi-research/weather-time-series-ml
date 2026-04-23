import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import joblib

# Load data
df = pd.read_csv("data/weather_dataset_2025.csv")

# Clean columns
df.columns = df.columns.str.strip()

print("Columns:", df.columns)

# Feature engineering (time series lags)
df['temp_lag1'] = df['Temperature_C'].shift(1)
df['temp_lag2'] = df['Temperature_C'].shift(2)

# Optional improvement features (VERY useful)
df['humidity_lag1'] = df['Humidity_%'].shift(1)
df['wind_lag1'] = df['Wind_Speed_km_h'].shift(1)

# Drop missing values from shifting
df = df.dropna()

# Features & target
X = df[['temp_lag1', 'temp_lag2', 'humidity_lag1', 'wind_lag1']]
y = df['Temperature_C']

# Train-test split (IMPORTANT)
split_index = int(len(df) * 0.8)

X_train, X_test = X[:split_index], X[split_index:]
y_train, y_test = y[:split_index], y[split_index:]

# Model
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("MAE:", mae)
print("RMSE:", rmse)

# Save model
joblib.dump(model, "model.pkl")

print("Model trained and saved successfully 🚀")