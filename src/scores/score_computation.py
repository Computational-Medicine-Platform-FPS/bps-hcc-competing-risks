"""
Script with the fomulas in polars for the main scores
"""

import polars as pl

try:
    from src.scores.score_A3B import (
        calculate_a3b_score,
        calculate_a3b_score_3,
        calculate_a3b_score_8,
    )

    A3B_SCORES = {
        "A3B_score_old": calculate_a3b_score,
        "A3B_score_8": calculate_a3b_score_8,
        "A3B_score_3": calculate_a3b_score_3,
    }
except ImportError:  # score_A3B is not versioned (see .gitignore)
    A3B_SCORES = {}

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
    # showing when all 'measurement_concept_name' were done at the same time
    return df.pivot(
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
    ).sort(["person_id", "measurement_date"])


def calculate_albi_score(df: pl.DataFrame) -> pl.DataFrame:
    """
    Calculate ALBI (Albumin-Bilirubin) score.

    Formula: ALBI = 0.66 × log10(Bilirubin (μmol/L)) − 0.085 × Albumin (g/L)

    Required columns:
        - Bilirubin.total: numeric, total bilirubin in μmol/L
        - Albumin: numeric, albumin in g/L

    Returns:
        DataFrame with additional column: ALBI_score
    """
    ALBI_score = (
        pl.when(pl.col("Bilirubin.total") != 0)
        .then(0.66 * pl.col("Bilirubin.total").log10() - 0.085 * pl.col("Albumin"))
        .otherwise(None)
        .alias("ALBI_score")
    )

    return df.with_columns(ALBI_score)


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


def calculate_apri_score(df: pl.DataFrame) -> pl.DataFrame:
    """
    Calculate APRI (AST to Platelet Ratio Index) score.

    Formula: APRI = (AST / 40) / PLT × 100

    Required columns:
        - Aspartate aminotransferase: numeric, AST in U/L
        - Platelets: numeric, platelet count in 10³/mm³

    Returns:
        DataFrame with additional column: APRI_score
    """
    APRI_score = (
        pl.when(pl.col("Platelets") != 0)
        .then((pl.col("Aspartate aminotransferase") / 40) / pl.col("Platelets") * 100)
        .otherwise(None)
        .alias("APRI_score")
    )

    return df.with_columns(APRI_score)


def calculate_fib4_score(df: pl.DataFrame) -> pl.DataFrame:
    """
    Calculate FIB-4 (Fibrosis-4) score.

    Formula: FIB-4 = (age × AST) / (PLT × √ALT)

    Required columns:
        - age_years: numeric, age in years
        - Aspartate aminotransferase: numeric, AST in U/L
        - Alanine aminotransferase: numeric, ALT in U/L
        - Platelets: numeric, platelet count in 10³/mm³

    Returns:
        DataFrame with additional column: FIB4_score
    """
    FIB4_score = (
        pl.when((pl.col("Platelets") != 0) & (pl.col("Alanine aminotransferase") != 0))
        .then(
            pl.col("age_years")
            * pl.col("Aspartate aminotransferase")
            / pl.col("Platelets")
            / pl.col("Alanine aminotransferase").sqrt()
        )
        .otherwise(None)
        .alias("FIB4_score")
    )

    return df.with_columns(FIB4_score)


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
        .when(pl.col("age_years") >= 60)  # Fixed: should be >= not <=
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
    **A3B_SCORES,
    "ALBI_score": calculate_albi_score,
    "aMAP_risk_score": calculate_amap_score,
    "APRI_score": calculate_apri_score,
    "FIB4_score": calculate_fib4_score,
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
        try:
            df_scores = scores_func_dict[score](df_scores)
            print(f" Computed {score}")
        except KeyError:
            print(f" No function found for {score}")

    return df_scores
