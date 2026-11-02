"""
This scripts applies the feature engineering defined in params.yaml using
the featurization functions defined in src/featurization/featurization.py
"""

import argparse
import os
import pathlib
import sys

from src.featurization import featurizers
from src.utils.files import read_params
from src.utils.TeeOutput import TeeOutput, print_params


def generate_features(input_dir: str | pathlib.Path, feat_params: dict) -> dict:
    """
    Generate features by applying a set of featurizer functions to an input directory.

    Parameters
    ----------
    input_dir : str or Path
        Path to the directory containing the input data.
    feat_params : dict
        Configuration dictionary with an ``apply_func`` key whose value is a list
        of single-key dicts mapping a featurizer name to its keyword arguments.
        Each entry must include an ``output_name`` key that determines the key
        under which the result is stored::

            {
                "apply_func": [
                    {"my_featurizer": {"output_name": "feat_a", "window": 5}},
                    ...
                ]
            }

    Returns
    -------
    dict
        Mapping of ``output_name`` to the corresponding featurizer output.

    Raises
    ------
    AssertionError
        If any featurizer entry is missing the ``output_name`` key.
    """
    features = {}
    input_dir = pathlib.Path(input_dir)  # normalize to Path regardless of input type
    for func_details in feat_params["apply_func"]:
        # Prepare function
        func_name = list(func_details.keys())[0]
        func_params = func_details[func_name].copy()

        # Add the input_dir to params
        func_params["input_dir"] = input_dir

        print(f"- Applying '{func_name}' with params:\n  {func_params}", flush=True)
        func = featurizers[func_name]
        # Make sure we have the output name and get it
        assert func_params.get("output_name", False), (
            " (!) No output_name for this function"
        )
        output_name = func_params.pop("output_name")
        # Apply and save
        features[output_name] = func(**func_params)

    return features


def main(params_file: str = "./params.yaml"):

    # -- Parameters ---------------------------------------------------
    params = read_params(params_file)
    gen_params = params["general_params"]
    feat_params = params["featurize_params"]
    # In training, index_date is the outcome date and time zero the prediction
    # date, the set_history horizon before it: age is taken there, as it is at
    # the landmarks and visits (index_date = time zero, horizon 0).
    for func_details in feat_params["apply_func"]:
        if "sociodemo_age_features" in func_details:
            func_details["sociodemo_age_features"]["horizon_days"] = params[
                "set_history_params"
            ]["horizon"]

    # Create dirs
    repo_data_folder = pathlib.Path(os.path.abspath(gen_params["repo_data_folder"]))
    input_dir = repo_data_folder / "history/"
    save_dir = repo_data_folder / "features/"
    os.makedirs(save_dir, exist_ok=True)

    # -- Start TeeOutput ----------------------------------------------
    original_stdout = sys.stdout
    tee = TeeOutput(save_dir / "output.log")
    sys.stdout = tee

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
    for pname, pvalue in gen_params.items():
        print_params(pname, pvalue)
    for pname, pvalue in feat_params.items():
        print_params(pname, pvalue)

    # -- Apply functions ----------------------------------------------
    print("Generating features...", flush=True)
    features = generate_features(input_dir, feat_params)

    # -- Checks -------------------------------------------------------
    for output_name, df in features.items():
        print(f" {output_name} data shape:", df.shape)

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
