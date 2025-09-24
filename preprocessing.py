import pandas as pd
import numpy as np

path_file = r"C:/Users/DANA/OneDrive/Desktop/Motor_Vehicle_Collisions_-_Crashes.csv"
data = pd.read_csv(path_file)


def load_csv(data):
   
    try:
        df = pd.read_csv(data)
        df.columns = df.columns.str.strip()
        print(f"Successfully loaded {data} with {len(df)} rows.")
        return df
    except FileNotFoundError:
        print(f"Error: The file was not found at {data}. Please check the path and filename.")
        return None

def basic_cleanup(df, required_cols=None):
   
    if required_cols:
        original_rows = len(df)
        df.dropna(subset=required_cols, inplace=True)
        dropped_rows = original_rows - len(df)
        if dropped_rows > 0:
            print(f"Dropped {dropped_rows} rows with missing values in required columns.")
    
    # Drop columns where all values are NaN
    df.dropna(axis='columns', how='all', inplace=True)
    
    # Add a unique row ID if it doesn't exist
    if 'row_id' not in df.columns:
        df.insert(0, 'row_id', np.arange(len(df)))
        
    print("Basic cleanup complete.")
    return df

def extract_datetime_features(df, datetime_cols=None):
   
    if not datetime_cols:
        return df
    
    for c in datetime_cols:
        try:
            # Convert column to datetime
            df[c] = pd.to_datetime(df[c])
            
            # Extract new features from the datetime object
            df[f"{c}_year"] = df[c].dt.year
            df[f"{c}_month"] = df[c].dt.month
            df[f"{c}_day"] = df[c].dt.day
            df[f"{c}_dayofweek"] = df[c].dt.dayofweek
        except Exception:
            print(f"⚠️ Warning: Could not convert column '{c}' to datetime. Skipping.")
            continue
            
    print("Datetime features extracted.")
    return df

def get_X_y(df, target_col):
   
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in the DataFrame.")
        
    X = df.drop(columns=[target_col])
    y = df[target_col].copy()
    
    return X, y
