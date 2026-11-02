"""
Pipelines for age and sex. Both are required: ColumnValidator raises if the
column is missing.
"""

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocessors.columnvalidator import ColumnValidator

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
