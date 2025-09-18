import pandas as pd

from src.utils.files import read_history_table


def age_sex(
    omop_socio: str,
    omop_cohort: str,
    col_gender: str,
    col_born: str,
    col_cohort: str,
    which_age: str,
) -> pd.DataFrame:

    # Read the table
    df_out = read_history_table(omop_cohort)
    df_socio = read_history_table(omop_socio)

    # df_out = pd.read_parquet('/home/user/projects/bps-pred-hepc/data/history/' + omop_outcome)
    # df_socio = pd.read_parquet('/home/user/projects/bps-pred-hepc/data/history/' + omop_socio)

    df = df_out.merge(df_socio, on="person_id")

    # Validate required columns exist
    required_cols = ["person_id", col_gender, col_cohort, col_born]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df[col_cohort] = pd.to_datetime(df[col_cohort])
    df[col_born] = pd.to_datetime(df[col_born])

    if which_age == "years":
        df["age_diag"] = round((df[col_cohort] - df[col_born]).dt.days / 365.25)
        df = df[df.age_diag >= 0]
    elif which_age == "days":
        df["age_diag"] = (df[col_cohort] - df[col_born]).dt.days
        df = df[df.age_diag >= 0]
    else:
        raise ValueError(f"Only can be applied in years and days")

    df[col_gender] = (
        df[col_gender]
        .str.replace("Mujer", "0")
        .str.replace("Hombre", "1")
        .astype("Int64")
    )

    df = df[["person_id", "age_diag", col_gender]]

    return df
