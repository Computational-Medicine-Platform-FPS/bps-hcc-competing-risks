"""
This scripts applies the feature engineering defined in params.yaml using
the featurization functions defined in src/featurization/featurization.py
"""

import argparse
import os
import pathlib
import sys

from src.featurization.featurization import featurizers
from src.utils.files import read_params
from src.utils.TeeOutput import TeeOutput, print_params


def main(params_file: str = "./params.yaml"):

    # -- Parameters ---------------------------------------------------
    params = read_params(params_file)
    gen_params = params["general_params"]
    feat_params = params["featurize_params"]
    set_history_score_params = params["set_history_score_params"]

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    save_dir = repo_data_folder / "scores_features/"
    os.makedirs(save_dir, exist_ok=True)

    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(save_dir / "output.log")
    sys.stdout = tee

    # %%
    # Early exit
    if not set_history_score_params:
        print(" Stage parameters not defined. Closing up early.")
        # -- Restore original stdout and close file -----------------------
        sys.stdout = original_stdout
        tee.close()

        return

    # -- Initial check ------------------------------------------------
    # Raise if nothing to apply
    apply_func = feat_params.get("apply_func", None)
    if apply_func is None:
        print("No function to apply.", flush=True)
        # Restore original stdout and close file
        sys.stdout = original_stdout
        tee.close()
        raise ValueError(
            "No function to apply. See featurize_params section in params.yaml"
        )

    # -- Print params info --------------------------------------------
    print("Params used:", flush=True)
    for pname, pvalue in feat_params.items():
        print_params(pname, pvalue)

    # -- Apply functions ----------------------------------------------
    features = {}
    print("Generating features...", flush=True)
    for func_details in feat_params["apply_func"]:
        # Prepare function
        func_name = list(func_details.keys())[0]
        func_params = func_details[func_name].copy()

        # Add the modified input_dir to params
        func_params["input_dir"] = "data/scores_history/"

        print(f"- Applying '{func_name}' with params:\n  {func_params}", flush=True)
        func = featurizers[func_name]
        # Make sure we have the output name and get it
        assert func_params.get(
            "output_name", False
        ), " (!) No output_name for this function"
        output_name = func_params.pop("output_name")
        # Apply and save
        features[output_name] = func(**func_params)

    # -- Checks -------------------------------------------------------
    for period, df in features.items():
        print(f" {period} data shape:", df.shape)

    # -- Saving -------------------------------------------------------
    print(f"Saving to {save_dir}", flush=True)
    for output_name, df in features.items():
        df.to_parquet(save_dir / f"{output_name}.parquet")

    # -- Restore original stdout and close file -----------------------
    sys.stdout = original_stdout
    tee.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generates features from the master table."
    )
    parser.add_argument(
        "--parameters_file",
        type=str,
        help="Parameters file. See guide.",
        default="./params.yaml",
    )
    args = parser.parse_args()
    main(args.parameters_file)

    # %%
