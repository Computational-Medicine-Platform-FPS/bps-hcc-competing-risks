import numpy as np
import pandas as pd
import pytest
from joblib import dump
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.crf_comparison import (
    forest_as_model,
    forest_as_score,
    forest_out_of_fold,
    forest_settings,
    preprocess,
    runs,
)
from src.run_score_comparison import evaluate
from src.utils.files import read_params

HORIZONS = [6, 12, 24, 36]
LABELS = ["Low", "Medium", "High"]
FOREST = {"n_estimators": 30, "min_samples_leaf": 15, "n_jobs": 1}


def fitted_pipeline(X):
    return Pipeline(
        [("scale", StandardScaler()), ("classifier", DummyClassifier())]
    ).fit(X, np.zeros(len(X)))


def landmark_cohort(n=1500, n_repeats=2, n_folds=5, seed=0):
    """Features, and the score comparison's frame: one row per (repeat,
    patient) with its fold, follow-up, event, a score and its groups. HCC rises
    with x0 and death with x1; x2 is a flag missing for some patients."""
    rng = np.random.default_rng(seed)
    ids = np.arange(1000, 1000 + n)
    x = rng.normal(size=(n, 3))
    features = pd.DataFrame(
        {
            "x0": x[:, 0],
            "x1": x[:, 1],
            "x2": np.where(rng.random(n) < 0.2, np.nan, (x[:, 2] > 0).astype(float)),
        },
        index=pd.Index(ids, name="person_id"),
    )
    t_hcc = rng.exponential(1 / (0.004 * np.exp(1.2 * x[:, 0])))
    t_death = rng.exponential(1 / (0.01 * np.exp(1.2 * x[:, 1])))
    censor = rng.uniform(1, 48, n)
    t = np.minimum.reduce([t_hcc, t_death, censor])
    event = np.select([t == t_hcc, t == t_death], [1, 2], 0)
    score = x[:, 0] + rng.normal(0, 1.5, n)
    group = np.array(LABELS)[np.digitize(score, np.quantile(score, [0.4, 0.8]))]
    rows = []
    for rep in range(n_repeats):
        p = rng.dirichlet([8, 1, 2], n)
        rows.append(
            pd.DataFrame(
                {
                    "repeat": rep,
                    "fold": rng.permutation(np.arange(n) % n_folds),
                    "person_id": ids,
                    "p_free": p[:, 0],
                    "p_hcc": p[:, 1],
                    "p_death": p[:, 2],
                    "aMAP": score,
                    "aMAP_group": group,
                    "t_months": t,
                    "event": event,
                    "years_since_diagnosis": rng.uniform(0.5, 10, n),
                    "sex": np.where(rng.random(n) < 0.7, "Male", "Female"),
                }
            )
        )
    return features, pd.concat(rows, ignore_index=True)


def save_fold_models(train_dir, features, n_repeats=2, n_folds=5):
    (train_dir / "models").mkdir(parents=True)
    for idx in range(n_repeats * n_folds):
        cv = {
            "repeat": idx // n_folds,
            "fold": idx % n_folds,
            "estimator": fitted_pipeline(features),
        }
        dump(cv, train_dir / f"models/cv_results_{idx}.pkl")
    return n_repeats * n_folds


def test_preprocess_sets_a_missing_value_below_the_training_range():
    X = pd.DataFrame(
        {"a": [1.0, 2.0, np.nan, 4.0], "b": [np.nan] * 4, "c": [0.0, 1.0, 1.0, np.nan]}
    )
    # Scaling that changes nothing and, as sklearn's scalers do, keeps NaN
    pipe = Pipeline(
        [
            ("scale", StandardScaler(with_mean=False, with_std=False)),
            ("classifier", DummyClassifier()),
        ]
    )
    pipe[:-1].fit(X)
    train = np.array([True, True, True, False])  # the 4 of column a is not train
    Z = preprocess(pipe, X, train)
    assert np.isfinite(Z).all()
    assert Z[2, 0] == 0.0  # min over the training rows (1) minus one
    assert (Z[:, 1] == 0.0).all()  # missing in every training row
    assert Z[3, 2] == -1.0


# The main run's composite split and the cause-specific one on HCC
@pytest.mark.parametrize(
    "split", [{"splitrule": "logrankCR"}, {"splitrule": "logrank", "cause": 1}]
)
def test_forest_predicts_each_patient_once_per_repeat_with_hcc_first(tmp_path, split):
    features, both = landmark_cohort()
    n_models = save_fold_models(tmp_path, features)
    forest = {**FOREST, **split}
    crf = forest_out_of_fold(both, features, tmp_path, n_models, HORIZONS, forest, 0)

    assert len(crf) == len(both)
    assert not crf.duplicated(["repeat", "person_id"]).any()
    merged = crf.merge(
        both[["repeat", "person_id", "fold"]], on=["repeat", "person_id"]
    )
    assert (merged["fold_x"] == merged["fold_y"]).all()  # its own fold's forest
    cif = crf.filter(like="cif_").to_numpy()
    assert ((cif >= 0) & (cif <= 1)).all()
    # Incidences grow with the horizon
    assert (crf["cif_hcc_36m"] >= crf["cif_hcc_6m"]).all()
    # Index 0 of the forest's causes is HCC (event 1), driven by x0
    x = features.loc[crf["person_id"]]
    assert np.corrcoef(crf["cif_hcc_12m"], x["x0"])[0, 1] > 0.3
    assert np.corrcoef(crf["cif_death_12m"], x["x1"])[0, 1] > 0.3
    assert abs(np.corrcoef(crf["cif_hcc_12m"], x["x1"])[0, 1]) < 0.2


def test_both_comparisons_run_through_the_score_comparison(tmp_path):
    features, both = landmark_cohort()
    n_models = save_fold_models(tmp_path / "train", features)
    crf = forest_out_of_fold(
        both, features, tmp_path / "train", n_models, HORIZONS, FOREST, 0
    )
    cfg = {
        "horizons_months": HORIZONS,
        "n_bootstrap": 3,
        "flag_fracs": [0.1, 0.3],
        "washout_months": [0, 6],
        "calibration_months": [12],
    }

    as_score = forest_as_score(both, crf, "cif_hcc_12m", "aMAP", LABELS)
    # Matched groups: the forest's groups have exactly the score's sizes
    for _, d in as_score.groupby("repeat"):
        assert (
            d["crf_group"].value_counts().sort_index()
            == d["aMAP_group"].value_counts().sort_index()
        ).all()
    evaluate(as_score, "crf", LABELS, cfg, None, "vs_ebm", tmp_path)
    auc = pd.read_csv(tmp_path / "vs_ebm_auc.csv")
    assert len(auc) == 2 * len(HORIZONS) * 2  # repeats x horizons x washouts
    assert np.allclose(auc["delta_auc"], auc["auc_ebm"] - auc["auc_score"])

    as_model = forest_as_model(both, crf, 12)
    p = as_model[["p_free", "p_hcc", "p_death"]].to_numpy()
    assert (p >= 1e-4).all()
    evaluate(as_model, "aMAP", LABELS, cfg, None, "vs_score", tmp_path)
    auc = pd.read_csv(tmp_path / "vs_score_auc.csv")
    # The forest knows x0, the score sees it through noise
    assert (auc.loc[auc["washout"] == 0, "delta_auc"] > 0).all()
    assert (tmp_path / "vs_score_brier.csv").exists()


def test_a_variant_replaces_settings_and_names_the_outputs():
    ccfg = read_params("params.yaml")["crf_comparison_params"]
    forest, tag = forest_settings(ccfg)
    assert tag == "" and forest == ccfg["forest"]
    forest, tag = forest_settings(ccfg, "logrank")
    assert tag == "_logrank"
    assert forest["splitrule"] == "logrank" and forest["cause"] == 1
    # The rest as in the main run
    assert forest["n_estimators"] == ccfg["forest"]["n_estimators"]
    assert forest["min_samples_leaf"] == ccfg["forest"]["min_samples_leaf"]
    assert ccfg["forest"]["splitrule"] == "logrankCR"  # not modified in place
    with pytest.raises(SystemExit, match="not in"):
        forest_settings(ccfg, "nonexistent")


def test_all_runs_the_main_run_then_every_variant():
    ccfg = {"forest": FOREST, "variants": {"b": {}, "a": {}}}
    assert runs(ccfg) == [None, "b", "a"]  # in params order
    assert runs({"forest": FOREST}) == [None]
    # The stage's runs: each one's outputs carry a distinct tag
    ccfg = read_params("params.yaml")["crf_comparison_params"]
    tags = [forest_settings(ccfg, v)[1] for v in runs(ccfg)]
    assert tags[0] == "" and len(set(tags)) == len(tags)
