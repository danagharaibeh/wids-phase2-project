from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

def get_model(model_name):
    model_name = model_name.lower()
    
    if model_name == 'ridge':
        model = Ridge(random_state=42)
    elif model_name == 'xgboost':
        model = XGBRegressor(random_state=42, n_jobs=-1)
    elif model_name == 'lightgbm':
        model = LGBMRegressor(random_state=42, n_jobs=-1)
    elif model_name == 'catboost':
        model = CatBoostRegressor(random_state=42, verbose=0)
    else:
        raise ValueError(f"Unsupported model name: {model_name}. Choose from 'ridge', 'xgboost', 'lightgbm', 'catboost'.")
    
    print(f"Initialized model: {model.__class__.__name__}")
    return model
