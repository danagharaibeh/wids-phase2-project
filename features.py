import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from feature_engine.imputation import MeanMedianImputer
from feature_engine.encoding import RareLabelEncoder
from sklearn.compose import ColumnTransformer

def get_column_lists(X):
    """
    Identifies and returns lists of numeric and categorical column names.
    
    Args:
        X (pd.DataFrame): The DataFrame containing features.
        
    Returns:
        tuple: A tuple containing lists of numeric and categorical column names.
    """
    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = X.select_dtypes(include='object').columns.tolist()
    return numeric_cols, categorical_cols

def build_preprocessor(numeric_cols, categorical_cols):
    """
    Builds and returns a ColumnTransformer for preprocessing features.
    
    Args:
        numeric_cols (list): A list of numeric column names.
        categorical_cols (list): A list of categorical column names.
        
    Returns:
        ColumnTransformer: The preprocessing transformer.
    """
    numeric_pipeline = Pipeline(steps=[
        ('imputer', MeanMedianImputer(imputation_method='median')),
        ('scaler', StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ('rare_label_encoder', RareLabelEncoder(tol=0.05)),
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot_encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('numeric', numeric_pipeline, numeric_cols),
            ('categorical', categorical_pipeline, categorical_cols)
        ],
        remainder='passthrough'
    )
    
    return preprocessor
