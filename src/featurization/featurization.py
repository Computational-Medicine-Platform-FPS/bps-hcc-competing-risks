"""
A registry of featurization functions that can be applied.
"""

from featurization.age_sex import age_sex
from featurization.bps import bps_event
from featurization.count import count_event
from featurization.measurement import measurements
from src.featurization.count import count_event
from src.featurization.sociodemo import (
    chronic_bps_features,
    sociodemo_age_features,
    sociodemo_cat_features,
)

featurizers = {
    "count_event": count_event,
    "sociodemo_age_features": sociodemo_age_features,
    "sociodemo_cat_features": sociodemo_cat_features,
    "chronic_bps_features": chronic_bps_features,
    "bps_event": bps_event,
    "age_sex": age_sex,
    "measurements": measurements,
}
