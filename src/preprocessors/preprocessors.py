"""
A registry of preprocessors that can be applied.
"""

from src.preprocessors.dropna import dropna
from src.preprocessors.imputer_analy import imputer_analy
from src.preprocessors.num import count_num, num, num_median
from src.preprocessors.sociodemo_prep import sociodemo_age, sociodemo_cat

preprocessors = {
    "num": num,
    "num_median": num_median,
    "count_num": count_num,
    "sociodemo_age_prep": sociodemo_age,
    "sociodemo_cat_prep": sociodemo_cat,
    "dropna": dropna,
    "imputer_analy": imputer_analy,
}
