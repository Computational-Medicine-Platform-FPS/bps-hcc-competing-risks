"""
Preprocessor for sociodemo and chronic bps.
"""

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
