import pandas as pd
import joblib
import click
from sklearn.metrics import mean_squared_error
import numpy as np

from src.preprocessing import load_csv, get_X_y

@click.command()
@click.option('--model', 'model_path', required=True, type=click.Path(exists=True), help='Path to the trained model or ensemble pkl file.')
@click.option('--input', 'input_path', required=True, type=click.Path(exists=True), help='Path to the holdout data CSV file.')
@click.option('--target', 'target_col', required=True, type=str, help='The name of the target column.')
def evaluate_model(model_path, input_path, target_col):
    """
    Evaluates a trained model or ensemble on a holdout dataset.
    """
    print("Starting model evaluation...")
    
    # Load the trained model or ensemble
    try:
        loaded_model_info = joblib.load(model_path)
        print(f"Successfully loaded model/ensemble from {model_path}")
    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}.")
        return
        
    # Check if it's an ensemble or a single model
    is_ensemble = 'model_data' in loaded_model_info

    # Load and prepare the holdout data
    df = load_csv(input_path)
    if df is None:
        return
        
    X_holdout, y_holdout = get_X_y(df, target_col)
    
    y_pred = None
    
    if is_ensemble:
        print("Performing evaluation on ensemble.")
        model_data = loaded_model_info['model_data']
        weights = loaded_model_info['weights']
        y_preds = []
        
        for name, info in model_data.items():
            feature_pipeline = info['feature_pipeline']
            model = info['model']
            X_holdout_processed = feature_pipeline.transform(X_holdout)
            y_pred_individual = model.predict(X_holdout_processed)
            y_preds.append(y_pred_individual)
            
        y_pred = np.average(y_preds, axis=0, weights=weights)
    else:
        print("Performing evaluation on a single model.")
        feature_pipeline = loaded_model_info['feature_pipeline']
        model = loaded_model_info['model']
        
        X_holdout_processed = feature_pipeline.transform(X_holdout)
        y_pred = model.predict(X_holdout_processed)
        
    # Inverse transform the predictions if a target scaler was used
    if 'target_scaler' in loaded_model_info and loaded_model_info['target_scaler'] is not None:
        scaler_y = loaded_model_info['target_scaler']
        y_pred = scaler_y.inverse_transform(y_pred.reshape(-1, 1)).flatten()
        y_holdout = scaler_y.inverse_transform(y_holdout.values.reshape(-1, 1)).flatten()

    # Calculate and report RMSE
    rmse = np.sqrt(mean_squared_error(y_holdout, y_pred))
    print(f"\nFinal Holdout RMSE: {rmse:.4f}")

if __name__ == '__main__':
    evaluate_model()
