"""
An example using an ExplainableBoostingClassifier from interpret package.
It has been adapted so it always return a float array.
"""

import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier


# The EBM returns predictions as <U32 dtype, which messes with scoring and
# prints. We are going to make a wrapper to fix that
class NumericEBM(ExplainableBoostingClassifier):
    def predict(self, X):
        # Get original predictions
        preds = super().predict(X)
        # Convert to numeric
        return np.array(preds).astype(float)

    def predict_proba(self, X):
        # Get original probabilities
        probs = super().predict_proba(X)
        # Ensure numeric
        return np.array(probs).astype(float)
