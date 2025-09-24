import pandas as pd
import numpy as np
import click
import optuna
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
import joblib

from preprocessing import load_csv, basic_cleanup, get_X_y
from features import FeaturePipeline
from models import get_model

@click.command()
@click.option('--train', 'train_path', required=True, type=click.Path(exists=True), help='Path to the training data CSV file.')
@click.option('--target', 'target_col', required=True, type=str, help='The name of the target column.')
@click.option('--model', 'model_name', required=True, type=str, help='The name of the model to tune.')
@click.option('--out', 'output_path', required=True, type=click.Path(), help='The output path for the best model.')
@click.option('--n_trials', default=10, type=int, help='Number of Optuna trials.')
@click.option('--scale_target', is_flag=True, help='If set, scales the target to [0, 1] for training and prediction.')
def hparam_search(train_path, target_col, model_name, output_path, n_trials, scale_target):
    """
    Performs hyperparameter search for a given model using Optuna.
    """
    print("Starting hyperparameter search...")

    df = load_csv(train_path)
    if df is None:
        return
        
    df = basic_cleanup(df, required_cols=[target_col])
    X, y = get_X_y(df, target_col)
    
    # Scale Target if required
    scaler_y = None
    if scale_target:
        scaler_y = MinMaxScaler()
        y = scaler_y.fit_transform(y.values.reshape(-1, 1)).flatten()

    # Identify feature types
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(include='object').columns.tolist()

    # Split data for cross-validation
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    def objective(trial):
        # Define hyperparameter search space for XGBoost (example)
        if model_name == 'xgboost':
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 1000, step=100),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
                'random_state': 42
            }
        else:
            raise ValueError(f"Hyperparameter search is not implemented for model: {model_name}")

        rmse_list = []
        for train_index, val_index in kf.split(X):
            X_train_fold, X_val_fold = X.iloc[train_index], X.iloc[val_index]
            y_train_fold, y_val_fold = y.iloc[train_index], y.iloc[val_index]

            # Fit and transform features
            feature_pipeline = FeaturePipeline(numeric_cols, categorical_cols)
            X_train_processed = feature_pipeline.fit(X_train_fold).transform(X_train_fold)
            X_val_processed = feature_pipeline.transform(X_val_fold)
            
            # Train and evaluate model
            model = get_model(model_name)
            model.set_params(**params)
            model.fit(X_train_processed, y_train_fold)
            y_pred = model.predict(X_val_processed)
            rmse = np.sqrt(mean_squared_error(y_val_fold, y_pred))
            rmse_list.append(rmse)
        
        return np.mean(rmse_list)

    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=n_trials)

    print("\nHyperparameter search complete.")
    print(f"Best trial: {study.best_trial.value}")
    print(f"Best parameters: {study.best_trial.params}")
    
    # Retrain best model on full dataset and save
    print("\nTraining best model on the full dataset...")
    best_params = study.best_trial.params
    best_model = get_model(model_name)
    best_model.set_params(**best_params)
    
    feature_pipeline = FeaturePipeline(numeric_cols, categorical_cols)
    X_processed = feature_pipeline.fit(X).transform(X)
    best_model.fit(X_processed, y)
    
    full_pipeline = {
        'feature_pipeline': feature_pipeline,
        'model': best_model,
        'target_scaler': scaler_y,
        'best_params': best_params
    }
    joblib.dump(full_pipeline, output_path)
    print(f"Best model pipeline saved to: {output_path}")

if __name__ == '__main__':
    hparam_search()
