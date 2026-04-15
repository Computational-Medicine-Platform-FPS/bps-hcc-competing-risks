"""
Example preprocessor.
Simple scaler with 0 imputing intended for counting-based features
"""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.preprocessors.columnvalidator import ColumnValidator

# Classic Standard Scaler
num = Pipeline(
    steps=[
        ("validator", ColumnValidator(default_fill_value=np.nan)),
        ("scaler", StandardScaler()),
        (
            "nan_0",
            SimpleImputer(missing_values=np.nan, strategy="constant", fill_value=0),
        ),
    ]
)

# Standard Scaler with median imputing
num_median = Pipeline(
    steps=[
        ("validator", ColumnValidator(default_fill_value=np.nan)),
        ("scaler", StandardScaler()),
        (
            "nan_median",
            SimpleImputer(missing_values=np.nan, strategy="median"),
        ),
    ]
)

# Robust Scaler with median imputing
num_median_robust = Pipeline(
    steps=[
        ("validator", ColumnValidator(default_fill_value=np.nan)),
        ("scaler", RobustScaler()),
        (
            "nan_median",
            SimpleImputer(missing_values=np.nan, strategy="median"),
        ),
    ]
)

# Standard scaler for counting features, filling nans with zero.
count_num = Pipeline(
    steps=[
        ("validator", ColumnValidator(default_fill_value=0)),
        ("scaler", StandardScaler()),
        (
            "nan_0",
            SimpleImputer(missing_values=np.nan, strategy="constant", fill_value=0),
        ),
    ]
)
