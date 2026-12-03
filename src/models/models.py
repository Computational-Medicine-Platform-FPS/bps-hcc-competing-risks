"""
A registry of models that can be applied.
"""

from interpret.glassbox import ExplainableBoostingClassifier

models = {
    "ebm": ExplainableBoostingClassifier,
}
