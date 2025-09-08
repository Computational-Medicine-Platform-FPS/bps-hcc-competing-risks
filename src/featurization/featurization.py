"""
A registry of featurization functions that can be applied.
"""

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
}

# %%
