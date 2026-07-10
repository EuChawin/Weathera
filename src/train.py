import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor

from preprocessing import load_and_clean_data, feature_engineering, get_prospective_features
from evaluate import evaluate_model, cross_validate_pipeline

def main():
    print("Loading data...")
    # Make sure this script can run from project root
    data_path = os.path.join("data", "raw", "thermostat_data.csv")
    df = load_and_clean_data(data_path, remove_zero_energy=True)
    
    print("Feature engineering...")
    df = feature_engineering(df)
    
    categorical, numerical = get_prospective_features()
    features = categorical + numerical
    
    print(f"Using {len(features)} features for prospective prediction.")
    
    X = df[features]
    # We predict the log of electricity consumption to handle the heavy right skew
    y = np.log1p(df['Electricity_Consumption_kWh'])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Define Preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', numerical),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical)
        ]
    )
    
    # 1. XGBoost Pipeline
    print("\nTraining XGBoost...")
    xgb_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42
        ))
    ])
    
    xgb_pipeline.fit(X_train, y_train)
    xgb_preds = np.expm1(xgb_pipeline.predict(X_test))
    evaluate_model(np.expm1(y_test), xgb_preds, "XGBoost (Test Set)")
    
    # 2. Random Forest Pipeline
    print("\nTraining Random Forest...")
    rf_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
    ])
    
    rf_pipeline.fit(X_train, y_train)
    rf_preds = np.expm1(rf_pipeline.predict(X_test))
    evaluate_model(np.expm1(y_test), rf_preds, "Random Forest (Test Set)")
    
    # 3. Ensemble
    print("\nEvaluating Ensemble (0.6 XGB + 0.4 RF)...")
    ensemble_preds = 0.6 * xgb_preds + 0.4 * rf_preds
    evaluate_model(np.expm1(y_test), ensemble_preds, "Ensemble (Test Set)")
    
    # Note: We won't run full CV here to save time during this run, but the evaluate.py has the function for it.
    
    # Save the full pipelines! This means we don't need a separate encoder.pkl anymore.
    print("\nSaving models...")
    os.makedirs("models", exist_ok=True)
    joblib.dump(xgb_pipeline, os.path.join("models", "xgb_pipeline.pkl"))
    joblib.dump(rf_pipeline, os.path.join("models", "rf_pipeline.pkl"))
    print("Saved to models/xgb_pipeline.pkl and models/rf_pipeline.pkl")
    
if __name__ == "__main__":
    main()
