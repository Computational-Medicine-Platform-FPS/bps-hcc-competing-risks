"""
Preprocessor for sociodemo and chronic bps.
"""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# One hot encoder for categories
sociodemo_age = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
    ]
)

# Classic Standard Scaler
sociodemo_cat = Pipeline(
    steps=[
        ("encoder", OneHotEncoder()),
        (
            "nan_0",
            SimpleImputer(missing_values=np.nan, strategy="constant", fill_value=0),
        ),
    ]
)
