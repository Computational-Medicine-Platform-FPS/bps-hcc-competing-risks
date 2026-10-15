"""
Compute follow up period
"""

# %%
# IMPORTS
import os

import dvc.api
import polars as pl
from dotenv import find_dotenv

# Switch to workspace, just in case
os.chdir(os.path.dirname(os.path.abspath(find_dotenv())))


# %%
# Compute mean follow up for a3G ppl.
rev = "prima-wads"
stage = "population_clean"

# OBSERVATION_PERIOD
# Load
with dvc.api.open(f"data/raw/OBSERVATION_PERIOD.parquet", rev=rev, mode="rb") as f:
    observation_period = pl.read_parquet(f)

    # Get last observation period
    obs_periods = (
        observation_period.group_by("person_id")
        .agg(
            [
                pl.col("observation_period_start_date").min().alias("obs_start"),
                pl.col("observation_period_end_date").max().alias("obs_end"),
            ]
        )
        .with_columns(
            [
                pl.col("obs_start").cast(pl.Date),
                pl.col("obs_end").cast(pl.Date),
            ]
        )
    )

with dvc.api.open(
    f"data/scores_restricted/restricted_A3B_score_3.parquet", rev=rev, mode="rb"
) as f:
    A3G = pl.read_parquet(f)
    # A3G = A3G.select(
    #     "person_id", "cirrhosis_date", "hcc_date", "index_date", "A3B_score_3"
    # )

# join everything
follow_up_df = (
    A3G.join(obs_periods, on="person_id", how="left")
    .filter(pl.col("outcome") == 1)
    .with_columns(
        (pl.col("obs_end") - pl.col("hcc_date")).dt.total_days().alias("follow-up")
    )
)
follow_up = follow_up_df.get_column("follow-up")

mean = follow_up.mean() / 12
median = follow_up.median() / 12
std = follow_up.std() / 12
q25 = follow_up.quantile(0.25) / 12
q75 = follow_up.quantile(0.75) / 12
iqr = q75 - q25


print(f"mean +- std: {mean:.2f} +- {std:.2f} (months)")
print(f"IQR (Q3, Q1): {iqr:.2f} ({q75:.2f}, {q25:.2f}) (months)")
print(f"median: {median:.2f} (months)")
