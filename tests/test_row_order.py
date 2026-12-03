"""Outputs that must not depend on the order polars happens to return rows in."""

import numpy as np
import polars as pl

from src.scores.score_computation import pivot_data


def test_pivot_data_is_the_same_for_any_input_order():
    # Several results of one test on one day are averaged: summed in another
    # order, the mean can differ in the last digits.
    rng = np.random.default_rng(0)
    n = 20_000
    df = pl.DataFrame(
        {
            "person_id": rng.integers(0, 200, n),
            "gender_concept_name": "MALE",
            "age_years": 60.0,
            "toronto_etiology": "HCV",
            "toronto_etiology_hcv_cured": "HCV_SVR",
            "measurement_date": rng.integers(0, 5, n),
            "measurement_source_value": rng.choice(["1", "2", "3"], n),
            "value_as_number": rng.random(n) * 1e3 + rng.random(n) * 1e-9,
        }
    ).with_columns(
        measurement_concept_shortname=pl.col("measurement_source_value").replace(
            {"1": "Platelets", "2": "Albumin", "3": "Bilirubin.total"}
        )
    )
    first = pivot_data(df, ["1", "2", "3"])
    for seed in range(3):
        shuffled = df.sample(fraction=1.0, shuffle=True, seed=seed)
        assert pivot_data(shuffled, ["1", "2", "3"]).equals(first)
    assert first.columns[-3:] == ["Albumin", "Bilirubin.total", "Platelets"]
