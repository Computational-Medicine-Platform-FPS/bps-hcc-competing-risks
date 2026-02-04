"""
A class to validate and align the columns that will be used by a preprocessor
"""

import warnings

import numpy as np
import pandas as pd
import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class ColumnValidator(BaseEstimator, TransformerMixin):
    """Validates and aligns columns with training schema."""

    def __init__(
        self,
        default_fill_value=0,
        feature_defaults=None,
        critical_features=None,
        allow_extra_columns=True,
    ):
        self.default_fill_value = default_fill_value
        self.feature_defaults = feature_defaults or {}
        self.critical_features = critical_features or []
        self.allow_extra_columns = allow_extra_columns
        self.feature_names_ = None

    def fit(self, X, y=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_ = X.columns.tolist()
        elif isinstance(X, pl.DataFrame):
            self.feature_names_ = X.columns
        elif hasattr(X, "shape"):
            self.feature_names_ = [f"feature_{i}" for i in range(X.shape[1])]
        else:
            raise ValueError(
                "X must be a pandas DataFrame, polars DataFrame, or have a 'shape' attribute"
            )

        if len(self.feature_names_) == 0:
            raise ValueError("X must have at least one column")

        return self

    def transform(self, X):
        check_is_fitted(self, "feature_names_")

        # Convert Polars to Pandas if needed
        if isinstance(X, pl.DataFrame):
            X = X.to_pandas()

        if not isinstance(X, pd.DataFrame):
            return X

        missing_cols = set(self.feature_names_) - set(X.columns)
        extra_cols = set(X.columns) - set(self.feature_names_)

        # Check critical features
        if self.critical_features:
            critical_missing = missing_cols & set(self.critical_features)
            if critical_missing:
                raise ValueError(f"Critical features missing: {critical_missing}")

        # Handle extra columns
        if extra_cols and not self.allow_extra_columns:
            raise ValueError(f"Unexpected columns: {extra_cols}")
        elif extra_cols:
            warnings.warn(f"ℹ️  Extra columns ignored: {extra_cols}", UserWarning)

        # Add missing columns
        for col in missing_cols:
            fill_value = self.feature_defaults.get(col, self.default_fill_value)
            warnings.warn(
                f"⚠️  Column '{col}' missing. Imputing with {fill_value}", UserWarning
            )
            X[col] = fill_value

        # Return columns in training order
        return X[self.feature_names_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_")
        return np.array(self.feature_names_)
