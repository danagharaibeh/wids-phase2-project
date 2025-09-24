import pandas as pd
import joblib
import click

from src.preprocessing import load_csv

@click.command()
@click.option('--model', 'model_path', required=True, type=click.Path(exists=True), help='Path to the trained model or ensemble pkl file.')
@click.option('--input', 'input_path', required=True, type=click.Path(exists=True), help='Path to the data CSV file for predictions.')
@click.option('--out', 'output_path', required=True, type=click.Path(), help='The output path for the predictions CSV file.')
def predict(model_path, input_path, output_path):
    """
    Makes predictions on a new dataset using a trained model or ensemble.
    """
    print("Starting prediction process...")
    
    # Load the trained model or ensemble
    try:
        loaded_model_info = joblib.load(model_path)
        print(f"Successfully loaded model/ensemble from {model_path}")
    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}.")
        return
        
    is_ensemble = 'model_data' in loaded_model_info

    # Load and prepare the new data for prediction
    df = load_csv(input_path)
    if df is None:
        return
        
    # Handle both single model and ensemble prediction
    if is_ensemble:
        print("Using ensemble for prediction.")
        model_data = loaded_model_info['model_data']
        weights = loaded_model_info['weights']
        
        predictions = []
        for name, info in model_data.items():
            feature_pipeline = info['feature_pipeline']
            model = info['model']
            
            # Transform features and predict
            X_processed = feature_pipeline.transform(df)
            y_pred_individual = model.predict(X_processed)
            predictions.append(y_pred_individual)
            
        final_predictions = np.average(predictions, axis=0, weights=weights)
    else:
        print("Using a single model for prediction.")
        feature_pipeline = loaded_model_info['feature_pipeline']
        model = loaded_model_info['model']
        
        # Transform features and predict
        X_processed = feature_pipeline.transform(df)
        final_predictions = model.predict(X_processed)
        
    # Inverse transform the predictions if a target scaler was used
    if 'target_scaler' in loaded_model_info and loaded_model_info['target_scaler'] is not None:
        scaler_y = loaded_model_info['target_scaler']
        final_predictions = scaler_y.inverse_transform(final_predictions.reshape(-1, 1)).flatten()

    # Save predictions to a CSV file
    predictions_df = pd.DataFrame(final_predictions, columns=['prediction'])
    predictions_df.to_csv(output_path, index=False)
    
    print(f"\nPredictions saved to: {output_path}")

if __name__ == '__main__':
    predict()
