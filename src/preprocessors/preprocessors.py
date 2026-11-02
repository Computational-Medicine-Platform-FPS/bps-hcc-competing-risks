"""
A registry of preprocessors that can be applied.
"""

from src.preprocessors.condition import condition_flag
from src.preprocessors.num import count_num, num_median_robust
from src.preprocessors.sociodemo_prep import sociodemo_age, sociodemo_gender

preprocessors = {
    "num_median_robust": num_median_robust,
    "count_num": count_num,
    "sociodemo_age_prep": sociodemo_age,
    "sociodemo_gender_prep": sociodemo_gender,
    "condition_flag": condition_flag,
}
