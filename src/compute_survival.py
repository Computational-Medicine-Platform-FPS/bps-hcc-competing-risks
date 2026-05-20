"""
Code to compute scores from the literature in the pipeline.
"""

# %%
import argparse
import os
import pathlib
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from lifelines import AalenJohansenFitter, KaplanMeierFitter, NelsonAalenFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import multivariate_logrank_test
from seaborn import set_palette, set_style

set_style("whitegrid")
set_palette("tab10")

from src.survival.survival import (
    fit_Aalen_Johansen,
    fit_Kaplan_Meier,
    fit_Nelson_Aalen,
    set_segmentation,
)
from src.utils.files import read_params
from src.utils.TeeOutput import TeeOutput, print_params


# %%
def main(
    params_file: str = "./params.yaml",
    params_segment_file: str = "./params_segmentation.yaml",
):

    # %%
    # -- Parameters ---------------------------------------------------
    print("Reading params...", flush=True)
    params = read_params(params_file)
    segmentation_params = read_params(params_segment_file)
    gen_params = params["general_params"]
    surv_params = params["survival_analysis_params"]

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir = repo_data_folder / "scores_restricted/"
    output_dir = repo_data_folder / "survival_analysis/"
    os.makedirs(output_dir, exist_ok=True)

    # %%
    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(output_dir / "output.log")
    sys.stdout = tee

    # %%
    # Early exit
    if not surv_params:
        print(" Stage parameters not defined. Closing up early.")
        # -- Restore original stdout and close file -----------------------
        sys.stdout = original_stdout
        tee.close()

        return

    # %%
    print("Params used:", flush=True)
    for pname, pvalue in surv_params.items():
        print_params(pname, pvalue)
    for pname, pvalue in segmentation_params.items():
        print_params(pname, pvalue)

    # %%
    # -- load relevant tables -----------------------------------------
    for set_score in segmentation_params["score_segmentation"]:
        print(f"Loading {set_score} data", flush=True)
        score_df = pl.read_parquet(input_dir / f"restricted_{set_score}.parquet")

        # %%
        print(" Setting segmentation... ", flush=True)
        segmentation = segmentation_params["score_segmentation"]
        score_segmentation = {
            key: value for key, value in segmentation.items() if key == set_score
        }
        data_survival = set_segmentation(score_df, score_segmentation)

        # %%
        print(" Fitting the estimators... ", flush=True)

        print("  Kaplan Meier... ", flush=True, end="")
        fig = fit_Kaplan_Meier(data_survival, score_segmentation, surv_params)
        fig.savefig(output_dir / f"Kaplan_Meier_{set_score}.png", dpi=300)
        fig.savefig(output_dir / f"Kaplan_Meier_{set_score}.pdf", dpi=300)
        print("Done!")

        print("  Nelson Aalen... ", flush=True, end="")
        fig = fit_Nelson_Aalen(data_survival, score_segmentation, surv_params)
        fig.savefig(output_dir / f"Nelson_Aalen_{set_score}.png", dpi=300)
        fig.savefig(output_dir / f"Nelson_Aalen_{set_score}.pdf", dpi=300)
        print("Done!")

        print("  Aalen Johansen... ", flush=True, end="")
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "once", message=".*Tied event times were detected.*"
            )
            fig = fit_Aalen_Johansen(data_survival, score_segmentation, surv_params)
        fig.savefig(output_dir / f"Aalen_Johansen_{set_score}.png", dpi=300)
        fig.savefig(output_dir / f"Aalen_Johansen_{set_score}.pdf", dpi=300)
        print("Done!")

    # %%
    # -- Restore original stdout and close file -----------------------
    print("Done!", flush=True)
    sys.stdout = original_stdout
    tee.close()


# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Performs survial analysis")
    parser.add_argument(
        "--parameters_file",
        type=str,
        help="Parameters file. See guide.",
        default="./params.yaml",
    )
    parser.add_argument(
        "--parameters_file_segmentation",
        type=str,
        help="Score segmentation parameters file",
        default="./params_segmentation.yaml",
    )
    args = parser.parse_args()
    main(args.parameters_file, args.parameters_file_segmentation)

    # %%
