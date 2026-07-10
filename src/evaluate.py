import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
import pandas as pd

def evaluate_model(y_true, y_pred, model_name="Model"):
    """
    Calculates and prints standard regression metrics.
    Note: Assumes inputs are in original scale (not log).
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    
    print(f"--- {model_name} Performance ---")
    print(f"MAE:  {mae:.4f} kWh")
    print(f"RMSE: {rmse:.4f} kWh")
    print(f"R²:   {r2:.4f}")
    print("-" * 30)
    
    return {"MAE": mae, "RMSE": rmse, "R2": r2}

def cross_validate_pipeline(pipeline, X, y, cv=5):
    """
    Performs K-Fold cross validation and returns average metrics.
    Note: y should be log1p transformed if using log target, and we inverse it here.
    """
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)
    metrics = {"MAE": [], "RMSE": [], "R2": []}
    
    for train_idx, test_idx in kf.split(X):
        # We need to handle both numpy arrays and pandas dataframes
        if isinstance(X, pd.DataFrame):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        else:
            X_train, X_test = X[train_idx], X[test_idx]
            
        if isinstance(y, pd.Series):
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        else:
            y_train, y_test = y[train_idx], y[test_idx]
            
        pipeline.fit(X_train, y_train)
        y_pred_log = pipeline.predict(X_test)
        
        y_pred = np.expm1(y_pred_log)
        y_true = np.expm1(y_test)
        
        metrics["MAE"].append(mean_absolute_error(y_true, y_pred))
        metrics["RMSE"].append(np.sqrt(mean_squared_error(y_true, y_pred)))
        metrics["R2"].append(r2_score(y_true, y_pred))
        
    print(f"--- CV Performance ({cv} folds) ---")
    print(f"MAE:  {np.mean(metrics['MAE']):.4f} ± {np.std(metrics['MAE']):.4f}")
    print(f"RMSE: {np.mean(metrics['RMSE']):.4f} ± {np.std(metrics['RMSE']):.4f}")
    print(f"R²:   {np.mean(metrics['R2']):.4f} ± {np.std(metrics['R2']):.4f}")
    print("-" * 35)
    
    return {k: np.mean(v) for k, v in metrics.items()}
