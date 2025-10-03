"""
Example preprocessor.
Simple scaler with 0 imputing intended for counting-based features
"""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Classic Standard Scaler
num = Pipeline(
    steps=[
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
        ("scaler", StandardScaler()),
        (
            "nan_median",
            SimpleImputer(missing_values=np.nan, strategy="median"),
        ),
    ]
)
