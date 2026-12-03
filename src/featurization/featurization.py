"""
A registry of featurization functions that can be applied.
"""

from src.featurization.condition import (
    flag_icd10cm_groups,
    flag_sliced_icd10cm_source_codes,
)
from src.featurization.drug_exposure import count_active_ingredient
from src.featurization.measurement import measurement_slope, measurements
from src.featurization.procedure import count_sliced_icd10pcs_source_codes
from src.featurization.sociodemo import (
    sociodemo_age_features,
    sociodemo_gender_features,
)
from src.featurization.visits import count_visit_concepts

featurizers = {
    "sociodemo_age_features": sociodemo_age_features,
    "sociodemo_gender_features": sociodemo_gender_features,
    "flag_sliced_icd10cm_source_codes": flag_sliced_icd10cm_source_codes,
    "flag_icd10cm_groups": flag_icd10cm_groups,
    "measurements": measurements,
    "measurement_slope": measurement_slope,
    "count_active_ingredient": count_active_ingredient,
    "count_visit_concepts": count_visit_concepts,
    "count_sliced_icd10pcs_source_codes": count_sliced_icd10pcs_source_codes,
}
