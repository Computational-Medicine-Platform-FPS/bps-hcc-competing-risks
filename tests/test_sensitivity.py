from datetime import date, datetime

import numpy as np
import pandas as pd
import polars as pl

from src.calibration_sensitivity import calendar_landmarks
from src.province_validation import DISTRICT_PROVINCE, blank_small, random_effects
from src.run_score_comparison import complete_labs, observed_expected


def test_every_district_has_one_of_eight_provinces():
    assert len(DISTRICT_PROVINCE) == 34
    assert len(set(DISTRICT_PROVINCE.values())) == 8


def test_random_effects_without_heterogeneity_is_the_fixed_effect():
    res = random_effects(np.array([0.05, 0.05, 0.05]), np.array([0.01, 0.02, 0.01]))
    assert res["tau2"] == 0 and res["i2"] == 0
    assert np.isclose(res["estimate"], 0.05)


def test_random_effects_widens_under_heterogeneity():
    se = np.full(4, 0.01)
    homogeneous = random_effects(np.full(4, 0.05), se)
    spread = random_effects(np.array([0.0, 0.1, 0.0, 0.1]), se)
    assert spread["tau2"] > 0 and spread["i2"] > 0.9
    width = spread["ci_high"] - spread["ci_low"]
    assert width > homogeneous["ci_high"] - homogeneous["ci_low"]


def test_blank_small_hides_counts_under_ten():
    df = blank_small(
        pd.DataFrame({"n": [9, 10], "n_hcc": [3, 12], "auc_ebm": [0.7, 0.8]})
    )
    assert df["n"].isna().tolist() == [True, False]
    assert df["n_hcc"].isna().tolist() == [True, False]
    assert df["auc_ebm"].notna().all()


def test_complete_labs_needs_all_key_labs_and_a_feature_row():
    measured = {"3039783_mean": 1.0, "3024929_mean": 1.0, "3024561_mean": 1.0}
    features = pd.DataFrame(
        [
            {**measured, "3006140_mean": 1.0},
            {**measured, "3006140_mean": np.nan},
        ],
        index=[10, 11],
    )
    out = complete_labs(features, [10, 11, 12])
    assert out["complete_labs"].to_list() == [
        "All measured",
        "Some missing",
        "Some missing",
    ]


def test_observed_expected_without_censoring_is_the_event_fraction():
    t = np.array([1.0, 2.0, 30.0, 30.0])
    e = np.array([1, 0, 0, 0])  # the event-free at 2 months is censored
    labels = np.array(["a", "a", "a", "a"])
    expected = {"m": np.full((4, 1), 0.25)}
    out = observed_expected(t, e, labels, np.array([12.0]), expected)
    assert np.isclose(out.loc[0, "observed"], 1 / 4)
    assert np.isclose(out.loc[0, "oe_m"], 1.0)


def test_calendar_landmarks_flag_a_visit_in_the_window_before():
    dt = pl.Datetime("us")
    events = pl.DataFrame(
        {
            "person_id": [1, 2],
            "entry_date": [datetime(2019, 6, 1), datetime(2019, 6, 1)],
            "end_date": [datetime(2023, 1, 1), datetime(2023, 1, 1)],
            "cancer_date": [None, None],
            "tips_date": [None, None],
        },
        schema_overrides={
            c: dt for c in ["entry_date", "end_date", "cancer_date", "tips_date"]
        },
    )
    # Patient 1 had a visit 4 months before the landmark, patient 2 seven.
    visits = pl.DataFrame(
        {"person_id": [1, 2], "index_date": [date(2019, 9, 1), date(2019, 6, 2)]}
    )
    (lm,) = calendar_landmarks(events, visits, [pd.Timestamp("2020-01-02")], 6)
    recent = dict(zip(lm["person_id"], lm["recent_lab"], strict=True))
    assert recent[1].startswith("Lab visit")
    assert recent[2].startswith("No lab visit")
