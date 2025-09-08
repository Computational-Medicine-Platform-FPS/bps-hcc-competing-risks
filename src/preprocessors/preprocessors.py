"""
A registry of preprocessors that can be applied.
"""

from preprocessors.num import num
from preprocessors.sociodemo_prep import sociodemo_age, sociodemo_cat

preprocessors = {
    "num": num,
    "sociodemo_age_prep": sociodemo_age,
    "sociodemo_cat_prep": sociodemo_cat,
}
