"""
Featurization subpackage for OMOP data processing in ML pipeline.
"""

# Import all featurizer functions and make them available at package level
from .condition import (
    count_non_chronic_condition,
    count_sliced_icd10cm_source_codes,
    count_sliced_icd10cm_standard_codes,
)
from .count import count_event
from .drug_exposure import count_active_ingredient
from .measurement import measurement_slope, measurements
from .procedure import count_sliced_icd10pcs_source_codes
from .sociodemo import (
    chronic_bps_features,
    sociodemo_age_features,
    sociodemo_cat_features,
)
from .visits import count_visit_concepts

# Define what gets imported with "from featurization import *"
__all__ = [
    "count_event",
    "sociodemo_age_features",
    "sociodemo_cat_features",
    "chronic_bps_features",
    "count_non_chronic_condition",
    "count_sliced_icd10cm_standard_codes",
    "count_sliced_icd10cm_source_codes",
    "bps_event",
    "age_sex",
    "measurements",
    "measurement_slope",
    "count_active_ingredient",
    "count_visit_concepts",
    "count_sliced_icd10pcs_source_codes",
]

# Import the featurizers dictionary for programmatic access
from .featurization import featurizers

# Make featurizers available at package level
__all__.extend(["featurizers"])
