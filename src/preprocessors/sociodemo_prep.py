"""
Preprocessor for sociodemo and chronic bps.
"""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessors.columnvalidator import ColumnValidator

# One hot encoder for categories
sociodemo_age = Pipeline(
    steps=[
        (
            "validator",
            ColumnValidator(
                default_fill_value=np.nan,
                critical_features=["age_at_index_days"],
            ),
        ),
        ("scaler", StandardScaler()),
    ]
)

# Legacy
sociodemo_cat = Pipeline(
    steps=[
        (
            "validator",
            ColumnValidator(
                default_fill_value=np.nan,
                critical_features=["gender_concept_id"],
            ),
        ),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
        (
            "nan_0",
            SimpleImputer(missing_values=np.nan, strategy="constant", fill_value=0),
        ),
    ]
)

#
sociodemo_gender = Pipeline(
    steps=[
        (
            "validator",
            ColumnValidator(
                critical_features=["Male"],
            ),
        ),
    ]
)
