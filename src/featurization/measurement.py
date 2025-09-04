import pandas as pd

from utils.files import read_history_table


def measurements(
    omop_measure: str,
    col_analy_name: str,
    col_analy_value: str,
    stadistic: list,
    clc_deleted: list,
) -> pd.DataFrame:

    # Read the table
    df = read_history_table(omop_measure)

    # df = pd.read_parquet('/home/user/projects/bps-pred-hepc/data/history/' + omop_measure)

    # Validate required columns exist
    required_cols = ["person_id", col_analy_name, col_analy_value]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df = df[df[col_analy_value] >= 0]
    df = df[~(df[col_analy_name].str.contains("|".join(clc_deleted)))]
    # df = df[df[col_analy_name]!="CLC60112"]
    df = (
        df.groupby(["person_id", col_analy_name])[col_analy_value]
        .agg(stadistic)
        .reset_index()
    )

    df_long = df.melt(
        id_vars=["person_id", col_analy_name],
        value_vars=stadistic,
        var_name="estadistico",
        value_name="valor",
    )

    df_wide = df_long.pivot_table(
        index="person_id", columns=[col_analy_name, "estadistico"], values="valor"
    )

    df_wide.columns = [f"{m}_{e}" for m, e in df_wide.columns]

    # Resetear índice si quieres que `person_id` sea columna normal
    df_wide = df_wide.reset_index()

    return df_wide
