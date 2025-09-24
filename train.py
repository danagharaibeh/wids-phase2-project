import argparse
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import MinMaxScaler
from preprocessing import load_csv, basic_cleanup, extract_datetime_features, get_X_y
from features import get_column_lists, build_preprocessor
from models import build_xgb, build_lgb, build_cat, build_ridge

path_file = r"C:/Users/DANA/OneDrive/Desktop/Motor_Vehicle_Collisions_-_Crashes.csv"
data = pd.read_csv(path_file)

def train(train_csv, target, model_name, out_path, datetime_cols=None, scale_target=False):
   
    print("Loading and preprocessing data...")
    df = data
    if df is None:
        return
    
    req = [target] + (datetime_cols or [])
    df = basic_cleanup(df, required_cols=req)
    if datetime_cols:
        df = extract_datetime_features(df, datetime_cols)
        
    X, y = get_X_y(df, target)
    
    num_cols, cat_cols = get_column_lists(X)
    preproc = build_preprocessor(num_cols, cat_cols)
    
    scaler = None
    if scale_target:
        print("Scaling target variable...")
        scaler = MinMaxScaler()
        y = scaler.fit_transform(np.array(y).reshape(-1, 1)).ravel()
        
    if model_name == "xgboost":
        model = build_xgb()
    elif model_name == "lightgbm":
        model = build_lgb()
    elif model_name == "catboost":
        model = build_cat()
    elif model_name == "ridge":
        model = build_ridge()
    else:
        raise ValueError("Unsupported model")
        
    pipeline = Pipeline([("preprocessor", preproc), ("model", model)])
    
    print("Performing cross-validation...")
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, scoring="neg_root_mean_squared_error", cv=cv, n_jobs=-1)
    mean_rmse = -np.mean(scores)
    std_rmse = np.std(scores)
    print(f"CV RMSE: {mean_rmse:.6f} ± {std_rmse:.6f}")
    
    print("Fitting the model pipeline on the full dataset...")
    pipeline.fit(X, y)
    
    joblib.dump({"pipeline": pipeline, "target_scaler": scaler}, out_path)
    print("Saved:", out_path)
    
    return mean_rmse

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train a machine learning model.")
    p.add_argument("--train", required=True, help="Path to the training data CSV file.")
    p.add_argument("--target", required=True, help="The name of the target column.")
    p.add_argument("--model", default="xgboost", help="The name of the model to train.")
    p.add_argument("--out", default="models/model.pkl", help="The output path for the trained model.")
    p.add_argument("--datetime", nargs="*", default=None, help="Optional: List of datetime columns to process.")
    p.add_argument("--scale_target", action="store_true", help="If set, scales the target to [0, 1].")
    
    args = p.parse_args()
    train(args.train, args.target, args.model, args.out, args.datetime, args.scale_target)
