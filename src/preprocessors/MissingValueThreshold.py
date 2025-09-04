# # -*- coding: utf-8 -*-
# """
# Model to drop variable with variance lower than a threshold
# """
# # Author: Lars Buitinck
# # License: 3-clause BSD

# import numpy as np
# from sklearn.base import BaseEstimator
# from sklearn.feature_selection._base import SelectorMixin
# from sklearn.utils.validation import check_is_fitted


# class MissingValueThreshold(SelectorMixin, BaseEstimator):
#     """Feature selector that removes all low-variance features.

#     This feature selection algorithm looks only at the features (X), not the
#     desired outputs (y), and can thus be used for unsupervised learning.

#     Read more in the :ref:`User Guide <variance_threshold>`.

#     Parameters
#     ----------
#     threshold : float, default=0
#         Features with a training-set variance lower than this threshold will
#         be removed. The default is to keep all features with non-zero variance,
#         i.e. remove the features that have the same value in all samples.

#     Attributes
#     ----------
#     variances_ : array, shape (n_features,)
#         Variances of individual features.

#     n_features_in_ : int
#         Number of features seen during :term:`fit`.

#         .. versionadded:: 0.24

#     feature_names_in_ : ndarray of shape (`n_features_in_`,)
#         Names of features seen during :term:`fit`. Defined only when `X`
#         has feature names that are all strings.

#         .. versionadded:: 1.0

#     See Also
#     --------
#     SelectFromModel: Meta-transformer for selecting features based on
#         importance weights.
#     SelectPercentile : Select features according to a percentile of the highest
#         scores.
#     SequentialFeatureSelector : Transformer that performs Sequential Feature
#         Selection.

#     Notes
#     -----
#     Allows NaN in the input.
#     Raises ValueError if no feature in X meets the variance threshold.

#     Examples
#     --------
#     The following dataset has integer features, two of which are the same
#     in every sample. These are removed with the default setting for threshold::

#         >>> from sklearn.feature_selection import VarianceThreshold
#         >>> X = [[0, 2, 0, 3], [0, 1, 4, 3], [0, 1, 1, 3]]
#         >>> selector = VarianceThreshold()
#         >>> selector.fit_transform(X)
#         array([[2, 0],
#                [1, 4],
#                [1, 1]])
#     """

#     def __init__(self, threshold=0.0):
#         self.threshold = threshold

#     def fit(self, X, y=None):
#         """Learn empirical variances from X.

#         Parameters
#         ----------
#         X : {array-like, sparse matrix}, shape (n_samples, n_features)
#             Data from which to compute variances, where `n_samples` is
#             the number of samples and `n_features` is the number of features.

#         y : any, default=None
#             Ignored. This parameter exists only for compatibility with
#             sklearn.pipeline.Pipeline.

#         Returns
#         -------
#         self : object
#             Returns the instance itself.
#         """

#         X = self._validate_data(
#             X,
#             accept_sparse=("csr", "csc"),
#             dtype=np.float64,
#             force_all_finite="allow-nan",
#         )

#         self.variances_ = (
#             np.sum(~np.isnan(X), axis=0) / len(X) > self.threshold
#         ).ravel()

#         if np.all(~np.isfinite(self.variances_) | (self.variances_ <= self.threshold)):
#             msg = "No feature in X meets the variance threshold {0:.5f}"
#             if X.shape[0] == 1:
#                 msg += " (X contains only one sample)"
#             raise ValueError(msg.format(self.threshold))

#         return self

#     def _get_support_mask(self):
#         check_is_fitted(self)

#         return self.variances_ > self.threshold

#     def _more_tags(self):
#         return {"allow_nan": True}


# src/preprocessors/MissingValueThreshold.py
import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator
from sklearn.feature_selection._base import SelectorMixin
from sklearn.utils.validation import check_array, check_is_fitted


class MissingValueThreshold(SelectorMixin, BaseEstimator):
    """
    Elimina columnas cuya fracción de NaN supere `threshold`.
    threshold: float en [0,1] = máximo % de NaN permitido para CONSERVAR.
    """

    def __init__(self, threshold=0.2):
        self.threshold = float(threshold)

    def fit(self, X, y=None):
        X_in = X
        X = check_array(
            X,
            accept_sparse=("csr", "csc"),
            dtype=np.float64,
            force_all_finite="allow-nan",
        )
        n_samples = X.shape[0]
        self.missing_fraction_ = np.mean(np.isnan(X), axis=0).ravel()
        self._support_mask = self.missing_fraction_ <= self.threshold
        self.n_features_in_ = X.shape[1]
        if hasattr(X_in, "columns"):
            # para get_feature_names_out
            self.feature_names_in_ = np.asarray(list(X_in.columns), dtype=object)

        if not np.any(self._support_mask):
            raise ValueError(f"No hay columnas que cumplan NaN ≤ {self.threshold:.3f}")
        return self

    def _get_support_mask(self):
        check_is_fitted(self, attributes=["_support_mask"])
        return self._support_mask

    # 👇 Evita la validación que rechaza NaN del SelectorMixin
    def transform(self, X):
        check_is_fitted(self, attributes=["_support_mask"])
        # Mantén DataFrame si entra DataFrame
        if hasattr(X, "iloc"):
            if X.shape[1] != self._support_mask.size:
                raise ValueError("Dimensión de columnas en transform != fit")
            return X.loc[:, self._support_mask]

        X = check_array(
            X, accept_sparse=("csr", "csc"), dtype=None, force_all_finite="allow-nan"
        )
        if sp.issparse(X):
            return X[:, self._support_mask]
        return X[:, self._support_mask]

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, attributes=["_support_mask"])
        if input_features is None and hasattr(self, "feature_names_in_"):
            input_features = self.feature_names_in_
        input_features = np.asarray(input_features, dtype=object)
        return input_features[self._support_mask]

    def _more_tags(self):
        # por compatibilidad con versiones que aún lean este tag
        return {"allow_nan": True}
