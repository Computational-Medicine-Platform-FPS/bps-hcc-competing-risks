"""
Preprocesor that drop if the row is na and scale de fucntion
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.preprocessors.MissingValueThreshold import MissingValueThreshold

# Transformer que elimina filas con nulos
# def imputer_analy(Threshold:float,stadistic: str )-> pd.DataFrame:
#     return Pipeline(steps=[
#         ("nan_filter", MissingValueThreshold(threshold=Threshold)),
#         ('log_transform', FunctionTransformer(np.log1p)),
#         ("imputer", SimpleImputer(strategy=stadistic)),
#         ])

imputer_analy = Pipeline(
    steps=[
        ("nan_filter", MissingValueThreshold(threshold=0.8)),
        ("log_transform", FunctionTransformer(np.log1p)),
        ("imputer", SimpleImputer(strategy="median")),
    ]
)
