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


class TestSociodemoCatPipeline:
    """Test suite for the categorical pipeline with OneHotEncoder."""

    @pytest.fixture
    def fresh_cat_pipeline(self):
        """Create a fresh copy of the cat pipeline for each test."""
        from src.preprocessors.sociodemo_prep import sociodemo_cat

        return copy.deepcopy(sociodemo_cat)

    @pytest.fixture
    def valid_cat_data(self):
        """Sample valid categorical data."""
        return pd.DataFrame(
            {"gender_concept_id": [8507, 8532, 8507, 8532, 8507]}  # Male/Female codes
        )

    def test_pipeline_fit_transform_valid_data(
        self, valid_cat_data, fresh_cat_pipeline
    ):
        """Test that pipeline successfully fits and transforms categorical data."""
        transformed = fresh_cat_pipeline.fit_transform(valid_cat_data).toarray()

        assert transformed is not None
        assert transformed.shape[0] == valid_cat_data.shape[0]
        # OneHotEncoder should create binary columns
        assert np.all((transformed == 0) | (transformed == 1))

    def test_pipeline_handles_nan_values(self, fresh_cat_pipeline):
        """Test that pipeline handles and imputes NaN values to 0."""
        data_with_nans = pd.DataFrame(
            {"gender_concept_id": [8507, np.nan, 8532, np.nan, 8507]}
        )

        transformed = fresh_cat_pipeline.fit_transform(data_with_nans).toarray()

        # After imputation, there should be no NaNs
        assert not np.isnan(transformed).any()
        # NaN rows should be have 1 in the last column after imputation
        assert np.all(transformed[1, -1] == 1)
        assert np.all(transformed[3, -1] == 1)

    def test_pipeline_one_hot_encoding_correctness(self, fresh_cat_pipeline):
        """Test that one-hot encoding produces correct binary vectors."""
        data = pd.DataFrame({"gender_concept_id": [1, 2, 1, 3]})

        fresh_cat_pipeline.fit(data)
        transformed = fresh_cat_pipeline.transform(data).toarray()

        # Each row should sum to 1 (one-hot property)
        assert np.all(np.sum(transformed, axis=1) == 1)
        # Should have 3 columns (one for each unique category)
        assert transformed.shape[1] == 3

    def test_pipeline_unseen_categories(self, valid_cat_data, fresh_cat_pipeline):
        """Test pipeline behavior with unseen categories during transform."""
        fresh_cat_pipeline.fit(valid_cat_data)

        # Create data with a new category
        new_data = pd.DataFrame({"gender_concept_id": [8507, 9999]})  # 9999 is unseen

        # OneHotEncoder with handle_unknown='ignore' should NOT raise
        # Instead, it should encode unseen categories as all zeros
        transformed = fresh_cat_pipeline.transform(new_data).toarray()

        # First row (8507) should be encoded normally
        assert transformed[0].sum() == 1  # One-hot encoded, one column is 1

        # Second row (9999 - unseen) should be all zeros
        assert transformed[1].sum() == 0  # All columns are 0 for unseen category

        # Shape should match: same number of rows, columns based on fit data
        assert transformed.shape[0] == 2

    def test_pipeline_multiple_unseen_categories(
        self, valid_cat_data, fresh_cat_pipeline
    ):
        """Test pipeline with multiple unseen categories."""
        fresh_cat_pipeline.fit(valid_cat_data)

        # Mix of seen and unseen categories
        new_data = pd.DataFrame({"gender_concept_id": [8507, 9999, 8532, 7777, 8507]})

        transformed = fresh_cat_pipeline.transform(new_data).toarray()

        # Rows with seen categories (indices 0, 2, 4) should sum to 1
        assert transformed[0].sum() == 1
        assert transformed[2].sum() == 1
        assert transformed[4].sum() == 1

        # Rows with unseen categories (indices 1, 3) should sum to 0
        assert transformed[1].sum() == 0
        assert transformed[3].sum() == 0

        # All rows should be present
        assert transformed.shape[0] == 5

    def test_pipeline_all_nan_input(self, fresh_cat_pipeline):
        """Test pipeline with all NaN input."""
        all_nan_data = pd.DataFrame({"gender_concept_id": [np.nan, np.nan, np.nan]})

        transformed = fresh_cat_pipeline.fit_transform(all_nan_data).toarray()

        # Should result in a columns of 1s after imputation
        assert np.all(transformed == 1)

    def test_pipeline_single_category(self, fresh_cat_pipeline):
        """Test pipeline with only one category."""
        single_cat_data = pd.DataFrame({"gender_concept_id": [8507, 8507, 8507]})

        transformed = fresh_cat_pipeline.fit_transform(single_cat_data).toarray()

        # Should have 1 column for the single category
        assert transformed.shape[1] == 1
        # All values should be 1
        assert np.all(transformed == 1)

    def test_pipeline_transform_consistency(self, valid_cat_data, fresh_cat_pipeline):
        """Test that transform produces consistent results after fit."""
        fresh_cat_pipeline.fit(valid_cat_data)

        transform1 = fresh_cat_pipeline.transform(valid_cat_data).toarray()
        transform2 = fresh_cat_pipeline.transform(valid_cat_data).toarray()

        np.testing.assert_array_equal(transform1, transform2)

    def test_pipeline_multiple_categories(self, fresh_cat_pipeline):
        """Test pipeline with multiple distinct categories."""
        data = pd.DataFrame({"gender_concept_id": [1, 2, 3, 4, 5, 1, 2, 3]})

        transformed = fresh_cat_pipeline.fit_transform(data).toarray()

        # Should have 5 columns (one for each unique category)
        assert transformed.shape[1] == 5
        # Each row should sum to 1
        assert np.all(np.sum(transformed, axis=1) == 1)

    def test_pipeline_mixed_nan_and_values(self, fresh_cat_pipeline):
        """Test pipeline with a mix of NaN and valid values."""
        data = pd.DataFrame(
            {"gender_concept_id": [8507, np.nan, 8532, 8507, np.nan, 8532]}
        )

        transformed = fresh_cat_pipeline.fit_transform(data).toarray()

        # No NaNs after imputation
        assert not np.isnan(transformed).any()
        # Check that non-NaN rows are properly encoded
        assert transformed.shape[0] == 6


class TestPipelineIntegration:
    """Integration tests for both pipelines."""

    @pytest.fixture
    def fresh_age_pipeline(self):
        """Create a fresh copy of the age pipeline for each test."""
        from src.preprocessors.sociodemo_prep import sociodemo_age

        return copy.deepcopy(sociodemo_age)

    @pytest.fixture
    def fresh_cat_pipeline(self):
        """Create a fresh copy of the cat pipeline for each test."""
        from src.preprocessors.sociodemo_prep import sociodemo_cat

        return copy.deepcopy(sociodemo_cat)

    def test_pipelines_on_combined_dataframe(
        self, fresh_age_pipeline, fresh_cat_pipeline
    ):
        """Test that both pipelines can work with a combined DataFrame."""
        data = pd.DataFrame(
            {
                "age_at_index_days": [10950, 18250, 25550],
                "gender_concept_id": [8507, 8532, 8507],
            }
        )

        age_transformed = fresh_age_pipeline.fit_transform(data[["age_at_index_days"]])
        cat_transformed = fresh_cat_pipeline.fit_transform(
            data[["gender_concept_id"]]
        ).toarray()

        assert age_transformed.shape[0] == cat_transformed.shape[0]
        assert age_transformed is not None
        assert cat_transformed is not None

    def test_pipelines_combined_output_shape(
        self, fresh_age_pipeline, fresh_cat_pipeline
    ):
        """Test combined output from both pipelines."""
        data = pd.DataFrame(
            {
                "age_at_index_days": [10950, 18250, 25550, 14600, 21900],
                "gender_concept_id": [8507, 8532, 8507, 8532, 8507],
            }
        )

        age_transformed = fresh_age_pipeline.fit_transform(data[["age_at_index_days"]])
        cat_transformed = fresh_cat_pipeline.fit_transform(
            data[["gender_concept_id"]]
        ).toarray()

        # Combine horizontally
        combined = np.hstack([age_transformed, cat_transformed])

        assert combined.shape[0] == data.shape[0]
        assert combined.shape[1] == age_transformed.shape[1] + cat_transformed.shape[1]

    def test_pipelines_with_missing_data(self, fresh_age_pipeline, fresh_cat_pipeline):
        """Test both pipelines handling missing data simultaneously."""
        data = pd.DataFrame(
            {
                "age_at_index_days": [10950, np.nan, 25550, 14600, np.nan],
                "gender_concept_id": [8507, 8532, np.nan, 8532, np.nan],
            }
        )

        age_transformed = fresh_age_pipeline.fit_transform(data[["age_at_index_days"]])
        cat_transformed = fresh_cat_pipeline.fit_transform(
            data[["gender_concept_id"]]
        ).toarray()

        # Age should have NaNs preserved
        assert np.isnan(age_transformed).sum() == 2
        # Categories should have NaNs imputed to 0
        assert not np.isnan(cat_transformed).any()


class TestPipelineEdgeCases:
    """Edge case tests for both pipelines."""

    @pytest.fixture
    def fresh_age_pipeline(self):
        """Create a fresh copy of the age pipeline for each test."""
        from src.preprocessors.sociodemo_prep import sociodemo_age

        return copy.deepcopy(sociodemo_age)

    @pytest.fixture
    def fresh_cat_pipeline(self):
        """Create a fresh copy of the cat pipeline for each test."""
        from src.preprocessors.sociodemo_prep import sociodemo_cat

        return copy.deepcopy(sociodemo_cat)

    def test_age_pipeline_all_same_values(self, fresh_age_pipeline):
        """Test age pipeline when all values are identical."""
        data = pd.DataFrame({"age_at_index_days": [10000, 10000, 10000, 10000]})

        transformed = fresh_age_pipeline.fit_transform(data)
        # When all values are the same, StandardScaler returns 0
        assert np.allclose(transformed, 0)

    def test_cat_pipeline_string_categories(self, fresh_cat_pipeline):
        """Test categorical pipeline with string categories."""
        data = pd.DataFrame({"gender_concept_id": ["M", "F", "M", "F", "O"]})

        transformed = fresh_cat_pipeline.fit_transform(data).toarray()

        assert transformed is not None
        assert transformed.shape[0] == 5
        assert transformed.shape[1] == 3  # Three unique categories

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
