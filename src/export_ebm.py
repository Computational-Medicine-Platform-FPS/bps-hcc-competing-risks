"""
Export the fitted HCC pipeline (preprocessing + ternary EBM) to plain JSON,
scored by deploy/hcc_ebm.py without interpret, scikit-learn or pickle.

Only the steps the pipeline actually uses are supported: ColumnValidator
(identity once the outer validator has added missing columns as NaN),
StandardScaler, RobustScaler and SimpleImputer with a fitted statistic, and
an EBM with continuous features. Anything else raises rather than exporting a
model that would silently score differently.
"""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.preprocessors.columnvalidator import ColumnValidator

FORMAT = "hcc-ebm-json/1"


def _steps(transformer, j):
    """Steps applied to column j of one ColumnTransformer block."""
    if transformer == "passthrough":
        return []
    steps = (
        transformer.steps if isinstance(transformer, Pipeline) else [("", transformer)]
    )
    out = []
    for name, step in steps:
        if step == "passthrough" or isinstance(step, ColumnValidator):
            continue
        if isinstance(step, StandardScaler):
            shift = step.mean_[j] if step.with_mean else 0.0
            scale = step.scale_[j] if step.with_std else 1.0
            out.append({"op": "affine", "shift": float(shift), "scale": float(scale)})
        elif isinstance(step, RobustScaler):
            shift = step.center_[j] if step.with_centering else 0.0
            scale = step.scale_[j] if step.with_scaling else 1.0
            out.append({"op": "affine", "shift": float(shift), "scale": float(scale)})
        elif isinstance(step, SimpleImputer):
            if not np.isnan(step.missing_values):
                raise NotImplementedError(f"{name}: imputer of non-NaN values")
            out.append({"op": "impute", "value": float(step.statistics_[j])})
        else:
            raise NotImplementedError(
                f"cannot export step {name!r} ({type(step).__name__})"
            )
    return out


def export_pipeline(clf: Pipeline) -> dict:
    """The fitted pipeline as a JSON-ready dict for deploy/hcc_ebm.py.

    Raises NotImplementedError for any step or EBM setting the scorer cannot
    reproduce, and ValueError if the exported columns do not line up with the
    EBM's features.
    """
    validator = clf.named_steps["validator"]
    preprocessor = clf.named_steps["preprocessor"]
    if clf.named_steps["feature_selection"] != "passthrough":
        raise NotImplementedError("feature selection is not exported")
    ebm = clf.named_steps["classifier"]
    if any(t != "continuous" for t in ebm.feature_types_in_):
        raise NotImplementedError("only continuous EBM features are exported")
    if ebm.link_ != "mlogit":
        raise NotImplementedError(f"link {ebm.link_!r}")

    features = []
    for _, transformer, cols in preprocessor.transformers_:
        if transformer == "drop" or len(cols) == 0:
            continue
        for j, col in enumerate(cols):
            features.append({"name": col, "steps": _steps(transformer, j)})
    if len(features) != len(ebm.bins_):
        raise ValueError(
            f"{len(features)} exported columns vs {len(ebm.bins_)} EBM features"
        )

    terms = []
    for feats, scores in zip(ebm.term_features_, ebm.term_scores_, strict=True):
        # Main effects use the finest binning, interactions the coarser level.
        cuts = [ebm.bins_[f][min(len(feats), len(ebm.bins_[f])) - 1] for f in feats]
        terms.append(
            {
                "features": [int(f) for f in feats],
                "names": [features[f]["name"] for f in feats],
                "cuts": [c.tolist() for c in cuts],
                "scores": np.asarray(scores).tolist(),
            }
        )

    return {
        "format": FORMAT,
        "classes": ["Event-free", "HCC", "Death or transplant without HCC"],
        "class_order_in_model": [int(c) for c in ebm.classes_],
        # As ColumnValidator does: a critical feature only matters if it is one
        # of the training columns (the repo lists gender_concept_id, which the
        # features name differently, so the pipeline never enforces it).
        "critical_features": [
            c for c in validator._critical_features if c in validator.feature_names_
        ],
        "features": features,
        "intercept": np.asarray(ebm.intercept_).tolist(),
        "terms": terms,
    }
