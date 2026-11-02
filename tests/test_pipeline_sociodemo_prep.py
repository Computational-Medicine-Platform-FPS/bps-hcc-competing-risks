import copy

import numpy as np
import pandas as pd
import pytest


class TestSociodemoAgePipeline:
    """Test suite for the age pipeline with StandardScaler."""

    @pytest.fixture
    def fresh_age_pipeline(self):
        """Create a fresh copy of the age pipeline for each test."""
        from src.preprocessors.sociodemo_prep import sociodemo_age

        return copy.deepcopy(sociodemo_age)

    @pytest.fixture
    def valid_age_data(self):
        """Sample valid age data."""
        return pd.DataFrame(
            {
                "age_at_index_days": [
                    10950,
                    18250,
                    25550,
                    14600,
                    21900,
                ]  # 30, 50, 70, 40, 60 years
            }
        )

    def test_pipeline_fit_transform_valid_data(
        self, valid_age_data, fresh_age_pipeline
    ):
        """Test that pipeline successfully fits and transforms valid data."""
        transformed = fresh_age_pipeline.fit_transform(valid_age_data)

        assert transformed is not None
        assert transformed.shape[0] == valid_age_data.shape[0]
        # StandardScaler should produce mean ≈ 0 and std ≈ 1
        assert np.abs(np.mean(transformed)) < 0.01
        assert np.abs(np.std(transformed, ddof=0) - 1.0) < 0.01

    def test_pipeline_handles_nan_values(self, fresh_age_pipeline):
        """Test that pipeline handles NaN values appropriately."""
        data_with_nans = pd.DataFrame(
            {"age_at_index_days": [10950, np.nan, 25550, 14600, np.nan]}
        )

        # StandardScaler should propagate NaNs
        transformed = fresh_age_pipeline.fit_transform(data_with_nans)
        assert np.isnan(transformed).sum() == 2

    def test_pipeline_single_value(self, fresh_age_pipeline):
        """Test pipeline with a single value."""
        single_value_data = pd.DataFrame({"age_at_index_days": [15000]})

        transformed = fresh_age_pipeline.fit_transform(single_value_data)
        # Single value should be scaled to 0
        assert transformed.shape == (1, 1)

    def test_pipeline_transform_consistency(self, valid_age_data, fresh_age_pipeline):
        """Test that transform produces consistent results after fit."""
        fresh_age_pipeline.fit(valid_age_data)

        transform1 = fresh_age_pipeline.transform(valid_age_data)
        transform2 = fresh_age_pipeline.transform(valid_age_data)

        np.testing.assert_array_almost_equal(transform1, transform2)

    def test_pipeline_preserves_shape(self, fresh_age_pipeline):
        """Test that output shape matches input shape."""
        data = pd.DataFrame(
            {"age_at_index_days": np.random.randint(0, 36500, size=100)}
        )

        transformed = fresh_age_pipeline.fit_transform(data)
        assert transformed.shape == data.shape

    def test_pipeline_negative_values(self, fresh_age_pipeline):
        """Test pipeline with negative age values (edge case)."""
        data = pd.DataFrame({"age_at_index_days": [-100, 0, 10000, 20000]})

        transformed = fresh_age_pipeline.fit_transform(data)
        assert transformed is not None
        assert transformed.shape[0] == data.shape[0]

    def test_pipeline_large_values(self, fresh_age_pipeline):
        """Test pipeline with very large age values."""
        data = pd.DataFrame(
            {"age_at_index_days": [36500, 40000, 50000]}  # Very old ages
        )

        transformed = fresh_age_pipeline.fit_transform(data)
        assert transformed is not None
        assert not np.isinf(transformed).any()


class TestPipelineEdgeCases:
    """Edge case tests for both pipelines."""

    @pytest.fixture
    def fresh_age_pipeline(self):
        """Create a fresh copy of the age pipeline for each test."""
        from src.preprocessors.sociodemo_prep import sociodemo_age

        return copy.deepcopy(sociodemo_age)


    def test_age_pipeline_all_same_values(self, fresh_age_pipeline):
        """Test age pipeline when all values are identical."""
        data = pd.DataFrame({"age_at_index_days": [10000, 10000, 10000, 10000]})

        transformed = fresh_age_pipeline.fit_transform(data)
        # When all values are the same, StandardScaler returns 0
        assert np.allclose(transformed, 0)


    def test_age_pipeline_extreme_outliers(self, fresh_age_pipeline):
        """Test age pipeline with extreme outliers."""
        data = pd.DataFrame(
            {
                "age_at_index_days": [
                    10000,
                    10100,
                    10200,
                    100000,
                ]  # Last value is extreme
            }
        )

        transformed = fresh_age_pipeline.fit_transform(data)

        assert transformed is not None
        assert not np.isinf(transformed).any()
        # The outlier should have a large standardized value
        assert np.max(np.abs(transformed)) > 1
