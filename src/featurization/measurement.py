import pandas as pd

from src.utils.files import read_history_table


# %%
def measurements(
    omop_measure: str,
    col_analy_name: str,
    col_analy_value: str,
    stats: list,
    clc_deleted: list,
) -> pd.DataFrame:

    # Read the table
    df: pd.DataFrame = read_history_table(omop_measure)

    # Validate required columns exist
    required_cols = ["person_id", col_analy_name, col_analy_value]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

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
