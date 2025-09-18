"""
A registry of models that can be applied.
"""

from sklearn.linear_model import LogisticRegressionCV

from src.models.NumericEBM import NumericEBM

models = {"lrcv": LogisticRegressionCV, "ebm": NumericEBM}
