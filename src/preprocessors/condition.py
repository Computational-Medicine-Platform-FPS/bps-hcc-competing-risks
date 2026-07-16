"""
Preprocessors for conditions.
"""

from sklearn.pipeline import Pipeline

from src.preprocessors.columnvalidator import ColumnValidator

condition_flag = Pipeline(
    steps=[
        (
            "validator",
            ColumnValidator(),
        ),
    ]
)
