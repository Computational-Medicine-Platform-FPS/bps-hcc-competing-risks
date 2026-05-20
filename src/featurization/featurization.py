"""
A registry of featurization functions that can be applied.
"""

from src.featurization.age_sex import age_sex
from src.featurization.bps import bps_event
from src.featurization.condition import (
    count_non_chronic_condition,
    count_sliced_icd10cm_source_codes,
    count_sliced_icd10cm_standard_codes,
    flag_icd10cm_groups,
    flag_sliced_icd10cm_source_codes,
)
from src.featurization.count import count_event
from src.featurization.drug_exposure import count_active_ingredient
from src.featurization.measurement import measurement_slope, measurements
from src.featurization.procedure import count_sliced_icd10pcs_source_codes
from src.featurization.sociodemo import (
    chronic_bps_features,
    sociodemo_age_features,
    sociodemo_cat_features,
    sociodemo_gender_features,
    sociodemo_location_features,
)
from src.featurization.visits import count_visit_concepts

featurizers = {
    "count_event": count_event,
    "sociodemo_age_features": sociodemo_age_features,
    "sociodemo_cat_features": sociodemo_cat_features,
    "sociodemo_gender_features": sociodemo_gender_features,
    "sociodemo_location_features": sociodemo_location_features,
    "chronic_bps_features": chronic_bps_features,
    "count_non_chronic_condition": count_non_chronic_condition,
    "count_sliced_icd10cm_standard_codes": count_sliced_icd10cm_standard_codes,
    "count_sliced_icd10cm_source_codes": count_sliced_icd10cm_source_codes,
    "flag_sliced_icd10cm_source_codes": flag_sliced_icd10cm_source_codes,
    "flag_icd10cm_groups": flag_icd10cm_groups,
    "bps_event": bps_event,
    "age_sex": age_sex,
    "measurements": measurements,
    "measurement_slope": measurement_slope,
    "count_active_ingredient": count_active_ingredient,
    "count_visit_concepts": count_visit_concepts,
    "count_sliced_icd10pcs_source_codes": count_sliced_icd10pcs_source_codes,
}
