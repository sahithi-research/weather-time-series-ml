import joblib
import pandas as pd

# Load model
model = joblib.load("model.pkl")

# Create input with SAME column names used in training
input_data = pd.DataFrame([{
    "temp_lag1": 22.5,
    "temp_lag2": 21.8,
    "humidity_lag1": 60,
    "wind_lag1": 12
}])

# Predict
prediction = model.predict(input_data)

print("Predicted Temperature:", prediction[0])