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
        feature_defaults=None,  # Changed from {} to None
        critical_features=None,  # Changed from [] to None
        allow_extra_columns=True,
    ):
        # CRITICAL: Store parameters EXACTLY as received without modification.
        # sklearn.base.clone() checks that constructor parameters are stored
        # as-is. If you modify them (e.g., convert None to {}), cloning fails
        # with "Cannot clone object... does not set or modifies parameter".
        self.default_fill_value = default_fill_value
        self.feature_defaults = feature_defaults
        self.critical_features = critical_features
        self.allow_extra_columns = allow_extra_columns

    def fit(self, X, y=None):
        # Handle None defaults HERE in fit(), not in __init__.
        # This ensures __init__ parameters remain unmodified for cloning.
        # Use internal attributes (with underscore prefix) for actual work.
        _feature_defaults = (
            self.feature_defaults if self.feature_defaults is not None else {}
        )
        _critical_features = (
            self.critical_features if self.critical_features is not None else []
        )

        # Store as instance variables for use in transform()
        # We use underscore prefix to distinguish from the constructor parameters
        self._feature_defaults = _feature_defaults
        self._critical_features = _critical_features

        # Extract and store feature names from training data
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
            raise TypeError(f"Expected a pandas or polars DataFrame, got {type(X)}")

        missing_cols = set(self.feature_names_) - set(X.columns)
        extra_cols = set(X.columns) - set(self.feature_names_)

        # Check critical features using internal attribute from fit()
        if self._critical_features:
            critical_missing = missing_cols & set(self._critical_features)
            if critical_missing:
                raise ValueError(f"Critical features missing: {critical_missing}")

        # Handle extra columns
        if extra_cols and not self.allow_extra_columns:
            raise ValueError(f"Unexpected columns: {extra_cols}")
        elif extra_cols:
            warnings.warn(f"ℹ️  Extra columns ignored: {extra_cols}", UserWarning)

        # Add missing columns using internal attribute from fit()
        if missing_cols:

            # Prepare all missing columns
            missing_data = {
                col: self._feature_defaults.get(col, self.default_fill_value)
                for col in missing_cols
            }

            # Warn about missing columns
            for col in missing_cols:
                fill_value = missing_data[col]
                warnings.warn(
                    f"⚠️  Column '{col}' missing. Imputing with {fill_value}",
                    UserWarning,
                )

            # Add all missing columns at once to avoid fragmentation
            missing_df = pd.DataFrame(missing_data, index=X.index)
            X = pd.concat([X, missing_df], axis=1)

        return X[self.feature_names_]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_")
        return np.array(self.feature_names_)
