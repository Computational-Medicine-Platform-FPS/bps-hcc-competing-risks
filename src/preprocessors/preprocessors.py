"""
A registry of preprocessors that can be applied.
"""

from src.preprocessors.condition import condition_flag
from src.preprocessors.dropna import dropna
from src.preprocessors.imputer_analy import imputer_analy
from src.preprocessors.num import count_num, num, num_median, num_median_robust
from src.preprocessors.sociodemo_prep import (
    sociodemo_age,
    sociodemo_cat,
    sociodemo_gender,
)

preprocessors = {
    "num": num,
    "num_median": num_median,
    "num_median_robust": num_median_robust,
    "count_num": count_num,
    "sociodemo_age_prep": sociodemo_age,
    "sociodemo_cat_prep": sociodemo_cat,
    "sociodemo_gender_prep": sociodemo_gender,
    "condition_flag": condition_flag,
    "dropna": dropna,
    "imputer_analy": imputer_analy,
}
