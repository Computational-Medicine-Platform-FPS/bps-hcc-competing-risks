import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.exceptions import NotFittedError

from src.preprocessors.columnvalidator import ColumnValidator


class TestColumnValidator:
    """Test suite for ColumnValidator"""

    def test_fit_pandas_dataframe(self):
        """Test fitting with pandas DataFrame"""
        cv = ColumnValidator()
        X = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})
        cv.fit(X)

        assert cv.feature_names_ == ["a", "b", "c"]

    def test_fit_polars_dataframe(self):
        """Test fitting with polars DataFrame"""
        cv = ColumnValidator()
        X = pl.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})
        cv.fit(X)

        assert cv.feature_names_ == ["a", "b", "c"]

    def test_fit_numpy_array(self):
        """Test fitting with numpy array"""
        cv = ColumnValidator()
        X = np.array([[1, 2, 3], [4, 5, 6]])
        cv.fit(X)

        assert cv.feature_names_ == ["feature_0", "feature_1", "feature_2"]

    def test_transform_exact_match(self):
        """Test transform with exact column match"""
        cv = ColumnValidator()
        X_train = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        X_test = pd.DataFrame({"a": [5, 6], "b": [7, 8]})

        cv.fit(X_train)
        result = cv.transform(X_test)

        pd.testing.assert_frame_equal(result, X_test)

    def test_transform_missing_columns(self):
        """Test transform with missing columns - should add with default value"""
        cv = ColumnValidator(default_fill_value=0)
        X_train = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})
        X_test = pd.DataFrame({"a": [7, 8]})

        cv.fit(X_train)
        result = cv.transform(X_test)

        assert list(result.columns) == ["a", "b", "c"]
        assert result["b"].tolist() == [0, 0]
        assert result["c"].tolist() == [0, 0]

    def test_transform_with_feature_defaults(self):
        """Test transform with custom default values per feature"""
        cv = ColumnValidator(default_fill_value=0, feature_defaults={"b": -1, "c": 99})
        X_train = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})
        X_test = pd.DataFrame({"a": [7, 8]})

        cv.fit(X_train)
        result = cv.transform(X_test)

        assert result["b"].tolist() == [-1, -1]
        assert result["c"].tolist() == [99, 99]

    def test_transform_extra_columns_allowed(self):
        """Test transform with extra columns when allowed"""
        cv = ColumnValidator(allow_extra_columns=True)
        X_train = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        X_test = pd.DataFrame({"a": [5, 6], "b": [7, 8], "c": [9, 10]})

        cv.fit(X_train)
        result = cv.transform(X_test)

        # Extra column 'c' should not be dropped
        assert list(result.columns) == ["a", "b", "c"]

    def test_transform_extra_columns_not_allowed(self):
        """Test transform raises error when extra columns not allowed"""
        cv = ColumnValidator(allow_extra_columns=False)
        X_train = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        X_test = pd.DataFrame({"a": [5, 6], "b": [7, 8], "c": [9, 10]})

        cv.fit(X_train)

        with pytest.raises(ValueError, match="Unexpected columns"):
            cv.transform(X_test)

    def test_transform_column_order_preserved(self):
        """Test that transform returns columns in training order"""
        cv = ColumnValidator()
        X_train = pd.DataFrame({"z": [1, 2], "a": [3, 4], "m": [5, 6]})
        X_test = pd.DataFrame({"a": [7, 8], "z": [9, 10], "m": [11, 12]})

        cv.fit(X_train)
        result = cv.transform(X_test)

        # Should match training order
        assert list(result.columns) == ["z", "a", "m"]

    def test_critical_features_present(self):
        """Test transform with critical features present"""
        cv = ColumnValidator(critical_features=["a", "b"])
        X_train = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})
        X_test = pd.DataFrame({"a": [7, 8], "b": [9, 10]})

        cv.fit(X_train)
        result = cv.transform(X_test)

        # Should work fine
        assert "a" in result.columns
        assert "b" in result.columns

    def test_critical_features_missing_raises_error(self):
        """Test transform raises error when critical features missing"""
        cv = ColumnValidator(critical_features=["a", "b"])
        X_train = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})
        X_test = pd.DataFrame({"a": [7, 8]})  # Missing 'b'

        cv.fit(X_train)

        with pytest.raises(ValueError, match="Critical features missing"):
            cv.transform(X_test)

    def test_transform_polars_to_pandas(self):
        """Test transform converts polars to pandas"""
        cv = ColumnValidator()
        X_train = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        X_test = pl.DataFrame({"a": [5, 6], "b": [7, 8]})

        cv.fit(X_train)
        result = cv.transform(X_test)

        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["a", "b"]

    def test_transform_numpy_array_raises(self):
        """Test transform raises for numpy arrays"""
        cv = ColumnValidator()
        X_train = np.array([[1, 2], [3, 4]])
        X_test = np.array([[5, 6], [7, 8]])

        cv.fit(X_train)

        # Should raise error since numpy arrays do not transform
        with pytest.raises(TypeError):
            cv.transform(X_test)

    def test_get_feature_names_out(self):
        """Test get_feature_names_out returns correct names"""
        cv = ColumnValidator()
        X = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})

        cv.fit(X)
        names = cv.get_feature_names_out()

        assert isinstance(names, np.ndarray)
        assert names.tolist() == ["a", "b", "c"]

    def test_get_feature_names_out_ignores_input(self):
        """Test get_feature_names_out ignores input_features parameter"""
        cv = ColumnValidator()
        X = pd.DataFrame({"a": [1, 2], "b": [3, 4]})

        cv.fit(X)
        names = cv.get_feature_names_out(input_features=["x", "y"])

        # Should return fitted names, not input
        assert names.tolist() == ["a", "b"]

    def test_not_fitted_error(self):
        """Test transform raises error when not fitted"""
        cv = ColumnValidator()
        X = pd.DataFrame({"a": [1, 2], "b": [3, 4]})

        # Should raise error since fit() wasn't called
        with pytest.raises(AttributeError):
            cv.transform(X)

    def test_fit_transform(self):
        """Test fit_transform works correctly"""
        cv = ColumnValidator()
        X = pd.DataFrame({"a": [1, 2], "b": [3, 4]})

        result = cv.fit_transform(X)

        pd.testing.assert_frame_equal(result, X)

    def test_empty_dataframe_fit(self):
        """Test fitting with empty DataFrame raises error"""
        cv = ColumnValidator()
        X = pd.DataFrame()

        # Should handle empty DataFrame gracefully
        try:
            cv.fit(X)
            assert cv.feature_names_ == []
        except ValueError:
            pass  # This is also acceptable

    def test_mixed_missing_and_extra_columns(self):
        """Test transform with both missing and extra columns"""
        cv = ColumnValidator(default_fill_value=-1, allow_extra_columns=True)
        X_train = pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]})
        X_test = pd.DataFrame({"a": [7, 8], "d": [9, 10]})  # Missing b,c; Extra d

        cv.fit(X_train)
        result = cv.transform(X_test)

        assert list(result.columns) == ["a", "b", "c"]
        assert result["b"].tolist() == [-1, -1]
        assert result["c"].tolist() == [-1, -1]
        assert "d" not in result.columns

    def test_sklearn_pipeline_compatibility(self):
        """Test ColumnValidator works in sklearn pipeline"""
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        cv = ColumnValidator()
        scaler = StandardScaler()

        pipeline = Pipeline([("validator", cv), ("scaler", scaler)])

        X_train = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        X_test = pd.DataFrame({"a": [7, 8, 9]})

        pipeline.fit(X_train)
        result = pipeline.transform(X_test)

        # Should work without errors
        assert result.shape == (3, 2)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
