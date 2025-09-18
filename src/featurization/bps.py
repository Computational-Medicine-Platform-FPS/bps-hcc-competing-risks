import pandas as pd

from src.utils.files import read_history_table


def bps_event(
    omop_bps: str,
    omop_socio: str,
    col_bps: str,
    col_bps_date: str,
    col_born: str,
    age_bps: bool,
    which_age: str,
    deleted_cies: list,
) -> pd.DataFrame:
    # Read the table
    df_bps = read_history_table(omop_bps)
    df_socio = read_history_table(omop_socio)
    # df_bps = pd.read_parquet('/home/user/projects/bps-pred-hepc/data/history/' + omop_bps)
    # df_socio = pd.read_parquet('/home/user/projects/bps-pred-hepc/data/history/' + omop_socio)
    df = df_bps.merge(df_socio, on="person_id")
    df = df[df.condition_type_concept_id == 32840]
    df = df[~(df[col_bps].str.contains("|".join(deleted_cies)))]

    if age_bps == False:

        # Validate required columns exist
        required_cols = ["person_id", col_bps]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        # Count occurrences by patient and specified column
        df = df.groupby(["person_id", col_bps]).size().reset_index(name="count")

        # Pivot to wide format
        df = df.pivot(index="person_id", columns=col_bps, values="count")

    else:
        required_cols = ["person_id", col_bps, col_born, col_bps_date]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        df[col_bps_date] = pd.to_datetime(df[col_bps_date])
        df[col_born] = pd.to_datetime(df[col_born])

        if which_age == "years":
            df["age_diag"] = round((df[col_bps_date] - df[col_born]).dt.days / 365.25)
            df = df[df.age_diag >= 0]
        elif which_age == "days":
            df["age_diag"] = (df[col_bps_date] - df[col_born]).dt.days
            df = df[df.age_diag >= 0]
        else:
            raise ValueError(f"Only can be applied in years and days")

        df = df.sort_values(["person_id", col_bps_date]).drop_duplicates(
            ["person_id", col_bps]
        )
        df = df.pivot_table(index="person_id", columns=col_bps, values="age_diag")
    # Fill NaN values with 0 since these represent no events
    # df = df.fillna(0).astype(int)

    # Reset index to make person_id a regular column
    df = df.reset_index()
    return df
