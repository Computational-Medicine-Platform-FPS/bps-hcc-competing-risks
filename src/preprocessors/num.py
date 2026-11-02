"""
Pipelines for numeric feature tables.
"""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.preprocessors.columnvalidator import ColumnValidator

# Laboratory statistics: robust scaling, then the training median for a test
# not done in the window (imputed after scaling, so it is the scaled median).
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

# Counts (full-feature variant): no record means zero.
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
