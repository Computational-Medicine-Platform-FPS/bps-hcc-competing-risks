"""
Diagnosis flags enter the model as they are (0/1); a patient with no
chronic-condition record at all keeps NaN, which the EBM bins apart.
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
