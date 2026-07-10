import pandas as pd
import numpy as np

def load_and_clean_data(filepath, remove_zero_energy=True):
    """
    Loads raw thermostat data, handles missing values, and optionally filters zero-energy rows.
    """
    df = pd.read_csv(filepath)
    
    # Drop columns with extremely high missing rates or irrelevant info
    cols_to_drop = ['Calendar Event', 'DM Offset', 'Wind Speed (km/h)']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    
    # Forward fill missing values (standard for time series sensors)
    df.ffill(inplace=True)
    
    # If any NaNs remain at the start, use median for numeric
    numeric_columns = df.select_dtypes(include=['number']).columns
    df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].median())
    
    # Filter zero energy rows
    if remove_zero_energy:
        df = df[df['Electricity_Consumption_kWh'] > 0].copy()
        
    return df

def feature_engineering(df):
    """
    Creates new features based on temperatures, humidity, and time.
    """
    df = df.copy()
    
    # Time features
    if 'Time' in df.columns:
        df['Hour'] = pd.to_datetime(df['Time'], format='%H:%M:%S', errors='coerce').dt.hour
        # Fill any missing hours with 0 just in case
        df['Hour'] = df['Hour'].fillna(0).astype(int)
    
    # Temperature differences
    df['temp_diff_outdoor'] = df['Outdoor Temp (F)'] - df['Current Temp (F)']
    df['temp_diff_heat'] = abs(df['Current Temp (F)'] - df['Heat Set Temp (F)'])
    df['temp_diff_cool'] = abs(df['Current Temp (F)'] - df['Cool Set Temp (F)'])
    
    # Interaction terms
    df['humidity_temp_interaction'] = df['Current Temp (F)'] * df['Current Humidity (%RH)']
    
    # Peak hour flag (12 PM to 6 PM)
    df['is_peak_hour'] = df['Hour'].apply(lambda x: 1 if 12 <= x <= 18 else 0)
    
    return df

def get_prospective_features():
    """
    Returns the list of features that can be known AHEAD of time.
    Excludes data leakage features like 'Cool Stage 1 (sec)', 'Heat Stage 1 (sec)', 'Fan (sec)'.
    """
    categorical = ['System Mode', 'Program Mode']
    numerical = [
        'Cool Set Temp (F)', 'Heat Set Temp (F)', 'Current Temp (F)', 
        'Current Humidity (%RH)', 'Outdoor Temp (F)', 
        'Thermostat Temperature (F)', 'Thermostat Humidity (%RH)',
        'Hour', 'temp_diff_outdoor', 'temp_diff_heat', 'temp_diff_cool',
        'is_peak_hour', 'humidity_temp_interaction'
    ]
    return categorical, numerical
