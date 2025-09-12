"""
A registry of preprocessors that can be applied.
"""

from preprocessors.dropna import dropna
from preprocessors.imputer_analy import imputer_analy
from preprocessors.num import num
from preprocessors.sociodemo_prep import sociodemo_age, sociodemo_cat

preprocessors = {
    "num": num,
    "sociodemo_age_prep": sociodemo_age,
    "sociodemo_cat_prep": sociodemo_cat,
    "dropna": dropna,
    "imputer_analy": imputer_analy,
}
