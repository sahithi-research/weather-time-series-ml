# Weather Time Series Forecasting (ML Project)

## Project Overview
This project predicts future temperature values using historical weather data. It uses a machine learning regression model (RandomForestRegressor) with time-series feature engineering (lag features).

The goal is to demonstrate how machine learning can be applied to real-world weather forecasting problems.

---

## Features
- Time-series feature engineering using lag variables
- Temperature prediction using past weather patterns
- Random Forest Regression model
- Model evaluation using MAE and RMSE
- Model persistence using joblib
- Separate prediction script for inference

---

## Project Structure

weather-time-series-ml/
│
├── data/
│   └── weather_dataset_2025.csv
│
├── train.py
├── predict.py
├── model.pkl
├── requirements.txt
├── README.md
└── .gitignore

---

## Dataset Features

- Date → Observation date  
- City → Location  
- Temperature_C → Target variable  
- Humidity_% → Humidity level  
- Wind_Speed_km_h → Wind speed  
- Precipitation_mm → Rainfall  
- Condition → Weather condition  

---

## Feature Engineering

Lag features used:
- temp_lag1 → previous day temperature  
- temp_lag2 → temperature 2 days ago  
- humidity_lag1 → previous day humidity  
- wind_lag1 → previous day wind speed  

These help capture time-based patterns.

---

## Model Training

Steps:
1. Load dataset  
2. Clean column names  
3. Create lag features  
4. Split data (80% train, 20% test)  
5. Train RandomForestRegressor  
6. Evaluate using MAE and RMSE  
7. Save model using joblib  

---

## Evaluation Metrics

- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)

---

## Prediction Example

Input:
- temp_lag1 = 22.5  
- temp_lag2 = 21.8  
- humidity_lag1 = 60  
- wind_lag1 = 12  

Output:
- Predicted Temperature = 29.6°C  

---

## Installation

Install all dependencies using:

```bash
pip install -r requirements.txt

## How to Run

### 1. Clone repo
```bash
git clone https://github.com/your-username/weather-time-series-ml.git
cd weather-time-series-ml
python train.py
python predict.py