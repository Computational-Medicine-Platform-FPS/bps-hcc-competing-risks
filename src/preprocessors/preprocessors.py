"""
A registry of preprocessors that can be applied.
"""

from preprocessors.num import num

preprocessors = {
    "num": num,
}
