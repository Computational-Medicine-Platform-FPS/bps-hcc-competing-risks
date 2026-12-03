"""
aMAP and THRI formulas, and their published risk categories.
"""

import polars as pl

# THRI etiology points (Sharma et al., J Hepatol 2018;68:92-99, Table 3).
# Cryptogenic cirrhosis, i.e. no recorded etiology, counts as Other.
THRI_ETIOLOGY_POINTS = {
    "HCV": 97,
    "HBV": 97,
    "Steatohepatitis": 54,
    "Other": 36,
    "Autoimmune": 0,
    "HCV_SVR": 0,
}


def pivot_data(df_raw, req_measurements):

    # subset the table
    df = df_raw.select(
        [
            "person_id",
            "gender_concept_name",
            "age_years",
            "toronto_etiology",
            "toronto_etiology_hcv_cured",
            "measurement_date",
            "measurement_source_value",
            "measurement_concept_shortname",
            "value_as_number",
        ]
    ).filter(pl.col("measurement_source_value").is_in(req_measurements))

    print(" Required measurements stats:")
    stats = (
        df.group_by(["measurement_source_value", "measurement_concept_shortname"])
        .len()
        .sort("len", descending=True)
    ).rename({"len": "n_total"})
    duplicate_counts = []
    for meas in req_measurements:
        tmp = df.filter(pl.col("measurement_source_value") == meas).select(
            "person_id", "measurement_date"
        )
        n_dup = tmp.filter(tmp.is_duplicated()).n_unique()
        duplicate_counts.append(
            {"measurement_source_value": meas, "n_duplicates": n_dup}
        )
    # Create a dataframe from duplicate counts and join to stats
    duplicates_df = pl.DataFrame(duplicate_counts)
    stats = stats.join(duplicates_df, on="measurement_source_value", how="left")

    print(stats)
    print(" Days with more than 1 entry were aggregated by the mean")

    # == Reformat it so we have a wide format
    # We aggregate by "mean", some days have more than 1 measurement.
    # This will give us a table with every measurement for patient,
    # showing when all 'measurement_concept_name' were done at the same time.
    # The rows are sorted first, so a mean of several values sums them in one
    # order in every run, and the columns are sorted rather than in the order
    # the tests are found.
    return (
        df.sort(
            "person_id",
            "measurement_date",
            "measurement_concept_shortname",
            "value_as_number",
        )
        .pivot(
            on="measurement_concept_shortname",
            values="value_as_number",
            index=[
                "person_id",
                "gender_concept_name",
                "age_years",
                "toronto_etiology",
                "toronto_etiology_hcv_cured",
                "measurement_date",
            ],
            aggregate_function="mean",
            sort_columns=True,
        )
        .sort(["person_id", "measurement_date"])
    )


def calculate_amap_score(df: pl.DataFrame) -> pl.DataFrame:
    """
    Calculate aMAP (age-Male-ALBI-Platelets) risk score.

    Formula: aMAP = (0.06 × age + 0.89 × sex + 0.48 × ALBI
                     - 0.01 × platelets + 7.4) / 14.77 × 100

    Required columns:
        - age_years: numeric, age in years
        - gender_concept_name: categorical (MALE/FEMALE)
        - Bilirubin.total: numeric, total bilirubin in μmol/L
        - Albumin: numeric, albumin in g/L
        - Platelets: numeric, platelet count in 10³/mm³

    Returns:
        DataFrame with additional column: aMAP_risk_score
    """
    aMAP_risk_score = (
        pl.when(pl.col("Bilirubin.total") != 0)
        .then(
            (
                0.06 * pl.col("age_years")
                + 0.89
                * pl.when(pl.col("gender_concept_name") == "MALE").then(1).otherwise(0)
                + 0.48
                * (0.66 * pl.col("Bilirubin.total").log10() - 0.085 * pl.col("Albumin"))
                - 0.01 * pl.col("Platelets")
                + 7.4
            )
            / 14.77
            * 100
        )
        .otherwise(None)
        .alias("aMAP_risk_score")
    )

    return df.with_columns(aMAP_risk_score)


def calculate_toronto_score(df: pl.DataFrame) -> pl.DataFrame:
    """
    Calculate Toronto HCC risk score for each row in the dataframe.

    See http://dx.doi.org/10.1016/j.jhep.2017.07.033

    Required columns:
        - age_years: numeric age in years
        - toronto_etiology: a THRI_ETIOLOGY_POINTS key, or null
        - toronto_etiology_hcv_cured: the same with HCV taken as cured
        - gender_concept_name: categorical (FEMALE, MALE)
        - Platelets: numeric platelet count

    Returns:
        DataFrame with additional columns: tor_risk_age, tor_etiology,
        tor_risk_gender, tor_risk_platelets, toronto_score and
        toronto_score_hcv_cured (diagnosis codes do not record SVR, which THRI
        scores as 0 etiology points: the two scores bound the true THRI)
    """

    # Age risk points
    tor_risk_age = (
        pl.when(pl.col("age_years") < 45)
        .then(pl.lit(0))
        .when((pl.col("age_years") >= 45) & (pl.col("age_years") < 60))
        .then(pl.lit(50))
        .when(pl.col("age_years") >= 60)
        .then(pl.lit(100))
    ).alias("tor_risk_age")

    # Etiology risk points; no recorded etiology is cryptogenic, i.e. Other.
    def etiology_points(col):
        return (
            pl.col(col)
            .fill_null("Other")
            .replace_strict(THRI_ETIOLOGY_POINTS, return_dtype=pl.Int64)
        )

    tor_etiology = etiology_points("toronto_etiology").alias("tor_etiology")

    # Gender risk points
    tor_risk_gender = (
        pl.when(pl.col("gender_concept_name") == "FEMALE")
        .then(pl.lit(0))
        .when(pl.col("gender_concept_name") == "MALE")
        .then(pl.lit(80))
        .otherwise(pl.lit(0))  # Added for safety
    ).alias("tor_risk_gender")

    # Platelet risk points (Table 3: 140-200 scores 20, above 200 nothing)
    tor_risk_platelets = (
        pl.when(pl.col("Platelets") < 80)
        .then(pl.lit(89))
        .when((pl.col("Platelets") >= 80) & (pl.col("Platelets") < 140))
        .then(pl.lit(70))
        .when((pl.col("Platelets") >= 140) & (pl.col("Platelets") <= 200))
        .then(pl.lit(20))
        .when(pl.col("Platelets") > 200)
        .then(pl.lit(0))
    ).alias("tor_risk_platelets")

    # Calculate total score
    toronto_score = (
        pl.col("tor_risk_age")
        + pl.col("tor_etiology")
        + pl.col("tor_risk_gender")
        + pl.col("tor_risk_platelets")
    ).alias("toronto_score")

    toronto_score_hcv_cured = (
        pl.col("tor_risk_age")
        + etiology_points("toronto_etiology_hcv_cured")
        + pl.col("tor_risk_gender")
        + pl.col("tor_risk_platelets")
    ).alias("toronto_score_hcv_cured")

    # Apply all calculations
    return df.with_columns(
        tor_risk_age,
        tor_etiology,
        tor_risk_gender,
        tor_risk_platelets,
    ).with_columns(
        toronto_score,
        toronto_score_hcv_cured,
    )


scores_func_dict = {
    "aMAP_risk_score": calculate_amap_score,
    "toronto_score": calculate_toronto_score,
}


def prepare_scores_data(df_raw, segmentation_params) -> pl.DataFrame:

    # Define codes used in score computation
    req_measurements = [
        "CLC00198",  # Platelets
        "CLC00504",  # Creatinine
        "CLC00506",  # Sodium
        "CLC00522",  # Bilirubin.total
        "CLC00541",  # Aspartate aminotransferase
        "CLC00606",  # Albumin
        "CLC00542",  # Alanine aminotransferase
        "CLC00813",  # Alpha-1-fetoprotein.tumor marker [Mass/volume] in Serum or Plasma
    ]

    df_scores = pivot_data(df_raw, req_measurements)

    val = df_scores.shape[0]
    print(f"-> Remaining days with records:    {val:>7}")
    val = df_scores["person_id"].n_unique()
    print(f"-> Remaining patients with recods: {val:>7}")

    print("Computing scores...")
    # Compute the scores
    for score in segmentation_params["score_segmentation"]:
        df_scores = scores_func_dict[score](df_scores)
        print(f" Computed {score}")

    return df_scores


def set_segmentation(scores, score_segmentation):
    """
    Add segment group columns to a DataFrame based on score ranges.

    Parameters
    ----------
    scores : pl.DataFrame
        Input DataFrame containing score columns.
    score_segmentation : dict
        Nested dictionary mapping score names to segment definitions.
        Format: {score_name: {segment_name: (low_lim, high_lim), ...}, ...}
        Ranges are half-open intervals [low_lim, high_lim).

    Returns
    -------
    pl.DataFrame
        DataFrame with added columns named '{score}_group' containing
        segment names for each score.
    """

    for score, segments in score_segmentation.items():
        when_then_expr = None

        if score not in scores.columns:
            raise ValueError(f"Score column '{score}' not found in DataFrame")

        for segment_name, (low_lim, high_lim) in segments.items():
            # Define the segment condition
            condition = (float(low_lim) <= pl.col(score)) & (
                pl.col(score) < float(high_lim)
            )

            # Build the when/then chain
            if when_then_expr is None:
                when_then_expr = pl.when(condition).then(pl.lit(segment_name))
            else:
                when_then_expr = when_then_expr.when(condition).then(
                    pl.lit(segment_name)
                )

        # Apply the segmentation for this score
        if when_then_expr is not None:
            scores = scores.with_columns(
                when_then_expr.otherwise(pl.lit(None)).alias(f"{score}_group")
            )

    return scores
