"""
Preprocesor that drop if the row is na and scale de fucntion
"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


# Transformer que elimina filas con nulos
def dropna_rows(X):
    if isinstance(X, pd.DataFrame):
        return X.dropna()
    else:  # si es numpy
        return X[~np.isnan(X).any(axis=1)]


dropna = Pipeline(
    steps=[
        ("dropna", FunctionTransformer(dropna_rows)),
        ("scaler", StandardScaler()),
    ]
)
