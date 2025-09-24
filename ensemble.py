import pandas as pd
import numpy as np
import joblib
import click
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tqdm import tqdm

from src.preprocessing import load_csv, basic_cleanup, get_X_y
from src.features import FeaturePipeline
from src.models import get_model

@click.command()
@click.option('--train', 'train_path', required=True, type=click.Path(exists=True), help='Path to the training data CSV file.')
@click.option('--target', 'target_col', required=True, type=str, help='The name of the target column.')
@click.option('--models', 'model_names', required=True, multiple=True, help='Names of the models to include in the ensemble.')
@click.option('--out', 'output_path', required=True, type=click.Path(), help='The output path for the ensemble info file.')
@click.option('--scale_target', is_flag=True, help='If set, scales the target to [0, 1] for training and prediction.')
def run_ensemble(train_path, target_col, model_names, output_path, scale_target):
    """
    Trains multiple models and creates a weighted average ensemble.
    """
    print("Starting ensemble training process...")

    df = load_csv(train_path)
    if df is None:
        return
        
    df = basic_cleanup(df, required_cols=[target_col])
    X, y = get_X_y(df, target_col)
    
    # Scale Target if required
    scaler_y = None
    if scale_target:
        print("Scaling target variable to [0, 1].")
        scaler_y = MinMaxScaler()
        y = scaler_y.fit_transform(y.values.reshape(-1, 1)).flatten()
        
    # Identify feature types
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(include='object').columns.tolist()

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    models_info = {}

    print(f"\nTraining and evaluating individual models ({len(model_names)} total)...")
    for model_name in tqdm(model_names):
        model = get_model(model_name)
        rmse_list = []
        
        for train_index, val_index in kf.split(X):
            X_train_fold, X_val_fold = X.iloc[train_index], X.iloc[val_index]
            y_train_fold, y_val_fold = y.iloc[train_index], y.iloc[val_index]
            
            # Fit and transform features
            feature_pipeline = FeaturePipeline(numeric_cols, categorical_cols)
            X_train_processed = feature_pipeline.fit(X_train_fold).transform(X_train_fold)
            X_val_processed = feature_pipeline.transform(X_val_fold)
            
            # Train model and get RMSE
            model.fit(X_train_processed, y_train_fold)
            y_pred = model.predict(X_val_processed)
            rmse = np.sqrt(mean_squared_error(y_val_fold, y_pred))
            rmse_list.append(rmse)
        
        avg_rmse = np.mean(rmse_list)
        print(f"\nModel: {model_name}, CV RMSE: {avg_rmse:.4f}")
        
        # Retrain model on full dataset
        print(f"Training {model_name} on full dataset...")
        full_pipeline = FeaturePipeline(numeric_cols, categorical_cols)
        X_processed = full_pipeline.fit(X).transform(X)
        model.fit(X_processed, y)
        
        models_info[model_name] = {
            'model': model,
            'feature_pipeline': full_pipeline,
            'cv_rmse': avg_rmse
        }

    # Compute weights for the ensemble
    print("\nComputing ensemble weights...")
    rmses = [info['cv_rmse'] for info in models_info.values()]
    inv_rmses = [1/rmse for rmse in rmses]
    total_inv_rmse = sum(inv_rmses)
    weights = [inv_rmse / total_inv_rmse for inv_rmse in inv_rmses]
    
    ensemble_info = {
        'model_names': model_names,
        'model_data': models_info,
        'weights': weights,
        'target_scaler': scaler_y
    }
    
    joblib.dump(ensemble_info, output_path)
    print(f"\nEnsemble information saved to: {output_path}")
    print("Use this file with predict_cli.py for ensemble predictions.")

if __name__ == '__main__':
    run_ensemble()
