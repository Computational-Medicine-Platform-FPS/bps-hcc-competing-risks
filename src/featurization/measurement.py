import pandas as pd
import polars as pl

from src.utils.files import root_folder


# %%
def measurements(
    omop_measure: str,
    col_analy_name: str,
    col_analy_value: str,
    stats: list,
    clc_deleted: list,
    excluded_type_concepts=None,
    included_type_concepts=None,
    excluded_concept_id=None,
    included_concept_id=None,
    input_dir: str = "data/history/",
) -> pd.DataFrame:

    # Read the table
    df = pl.read_parquet(root_folder / input_dir / f"{omop_measure}.parquet")
    df = df.to_pandas()

    # Validate required columns exist
    required_cols = ["person_id", col_analy_name, col_analy_value]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # -- Clean MEASUREMENT --
    # Remove or keep instances of condition_type_concept_id
    if excluded_type_concepts:
        df = df[~df["measurement_type_concept_id"].isin(excluded_type_concepts)]
    if included_type_concepts:
        df = df[df["measurement_type_concept_id"].isin(excluded_type_concepts)]

    # Remove or keep instances of measurement_concept_id
    if excluded_concept_id:
        df = df[~df["measurement_concept_id"].isin(excluded_concept_id)]
    if included_concept_id:
        df = df[df["measurement_concept_id"].isin(included_concept_id)]

    # Clean table from negative values
    df = df[df[col_analy_value] >= 0]

    # Remove rows that do not contains clc_deleted codes.
    if clc_deleted:
        # Transform to string
        clc_deleted_str = [str(i) for i in clc_deleted]
        df = df[~(df[col_analy_name].astype(str).isin(clc_deleted_str))]

    # Group by person_id and compute statistics in statistic
    df = (
        df.groupby(["person_id", col_analy_name])[col_analy_value]
        .agg(stats)
        .reset_index()
    )

    # Melt to long format (Normalization pre-pivoting)
    df_long = df.melt(
        id_vars=["person_id", col_analy_name],
        value_vars=stats,
        var_name="stat",
        value_name="valor",
    )

    # Pivot to wide format (We need one row per patient)
    df_wide = df_long.pivot_table(
        index="person_id", columns=[col_analy_name, "stat"], values="valor"
    )
    # Rename columns to a readable format
    df_wide.columns = [f"{m}_{e}" for m, e in df_wide.columns]

    # Reset index to make person_id a regular column
    df_wide = df_wide.reset_index()

    return df_wide


# %%
def measurement_slope(
    excluded_type_concepts=None,
    included_type_concepts=None,
    excluded_concept_id=None,
    included_concept_id=None,
    input_dir: str = "data/history/",
) -> pd.DataFrame:
    # Read the table
    df = pl.read_parquet(root_folder / input_dir / "MEASUREMENT.parquet")

    # -- Clean MEASUREMENT --
    # Remove or keep instances of condition_type_concept_id
    if excluded_type_concepts:
        df = df.filter(
            ~(pl.col("measurement_type_concept_id").is_in(excluded_type_concepts))
        )
    if included_type_concepts:
        df = df.filter(
            (pl.col("measurement_type_concept_id").is_in(included_type_concepts))
        )

    # Remove or keep instances of measurement_concept_id
    if excluded_concept_id:
        df = df.filter(~(pl.col("measurement_concept_id").is_in(excluded_concept_id)))
    if included_concept_id:
        df = df.filter((pl.col("measurement_concept_id").is_in(included_concept_id)))

    # Clean table from negative values
    df = df.filter(pl.col("value_as_number") >= 0)

    # Create a first_date column with the first date for each
    # patient and measurement_concept_id
    df = (
        df.with_columns(
            [
                pl.col("measurement_date")
                .min()
                .over(["person_id", "measurement_concept_id"])
                .alias("first_date")
            ]
            # Compute number of days since first date
        )
        .with_columns(
            days_since_start=(
                pl.col("measurement_date") - pl.col("first_date")
            ).dt.total_days()
        )
        .select(
            [
                "person_id",
                "measurement_concept_id",
                "days_since_start",
                "value_as_number",
            ]
        )
    )

    #
    person_col = "person_id"
    variable_col = "measurement_concept_id"
    x = "days_since_start"
    y = "value_as_number"
    result = (
        df.group_by([person_col, variable_col])
        .agg(
            [
                pl.col(x).mean().alias("x_mean"),
                pl.col(y).mean().alias("y_mean"),
                (pl.col(x) * pl.col(y)).mean().alias("xy_mean"),
                pl.col(x).pow(2).mean().alias("x2_mean"),
                pl.len().alias("n"),
            ]
        )
        .with_columns(
            [
                # slope = (xy_mean - x_mean * y_mean) / (x2_mean - x_mean^2)
                (
                    (pl.col("xy_mean") - pl.col("x_mean") * pl.col("y_mean"))
                    / (pl.col("x2_mean") - pl.col("x_mean").pow(2))
                ).alias("slope")
            ]
        )
        .with_columns(
            [
                # intercept = y_mean - slope * x_mean
                (pl.col("y_mean") - pl.col("slope") * pl.col("x_mean")).alias(
                    "intercept"
                )
            ]
        )
        .select([person_col, variable_col, "slope", "intercept"])
    )

    # Pivot to have only one row per patient
    result = result.pivot(
        on=variable_col, index="person_id", values=["slope", "intercept"]
    )

    return result.to_pandas()


result = measurement_slope()
