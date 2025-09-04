"""
A registry of preprocessors that can be applied.
"""

from preprocessors.dropna import dropna
from preprocessors.imputer_analy import imputer_analy
from preprocessors.num import num
from preprocessors.num_copy import num_copy
from preprocessors.sociodemo_prep import sociodemo_age, sociodemo_cat

preprocessors = {
    "num": num,
    "sociodemo_age_prep": sociodemo_age,
    "sociodemo_cat_prep": sociodemo_cat,
    "num_copy": num_copy,
    "dropna": dropna,
    "imputer_analy": imputer_analy,
}
