"""This script contains functions that help with file management."""

import os
from pathlib import Path

import pandas as pd
import polars as pl
import yaml
from dotenv import find_dotenv

# Retrieve the root folder
root_folder = Path(os.path.dirname(find_dotenv()))


def read_params(params_file: str = "./params.yaml") -> dict:
    """Read a yaml file and return as a dict

    Parameters
    ----------
    params_file: str
        Path to params file. Defaults to params.yaml in current directory.

    Returns:
        params: dict
        Python dictionary with parameters
    """
    with open(params_file, "r", encoding="utf-8") as config_file:
        # Use safe_load to prevent arbitrary code execution
        params = yaml.safe_load(config_file)
    return params


def read_raw_table(
    omop_table_name: str, output_frame: str = "pandas"
) -> pd.DataFrame | pl.DataFrame:
    """Reads a file from the raw data and returns
    a dataframe with its contents.

    Parameters
    ----------
    omop_table_name : str
        Name of the requested OMOP table
    output_frame : str, default pandas
        Type of dataframe to return. Currently supports:
        - pandas dataframe
        - polars dataframe

    Returns
    -------
    pd.DataFrame
        Dataframe with the data contained in the OMOP table
    """

    params = read_params(root_folder / "params.yaml")
    repo_data_folder = root_folder / params["general_params"]["repo_data_folder"]
    filename = f"{repo_data_folder}/raw/{omop_table_name}.parquet"
    df = pl.read_parquet(filename)
    if output_frame == "pandas":
        return df.to_pandas()
    elif output_frame == "polars":
        return df
    else:
        raise ValueError("Requested output_frame not supported")


def read_clean_table(
    omop_table_name: str, output_frame: str = "pandas"
) -> pd.DataFrame | pl.DataFrame:
    """Reads a file from the raw data and returns
    a dataframe with its contents.

    Parameters
    ----------
    omop_table_name : str
        Name of the requested OMOP table
    output_frame : str, default pandas
        Type of dataframe to return. Currently supports:
        - pandas dataframe
        - polars dataframe

    Returns
    -------
    pd.DataFrame
        Dataframe with the data contained in the OMOP table
    """

    params = read_params(root_folder / "params.yaml")
    repo_data_folder = root_folder / params["general_params"]["repo_data_folder"]
    filename = f"{repo_data_folder}/clean/{omop_table_name}.parquet"
    df = pl.read_parquet(filename)
    if output_frame == "pandas":
        return df.to_pandas()
    elif output_frame == "polars":
        return df
    else:
        raise ValueError("Requested output_frame not supported")


def read_population_table(
    omop_table_name: str, output_frame: str = "pandas"
) -> pd.DataFrame | pl.DataFrame:
    """Reads a file from the set_population stage and returns
    a dataframe with its contents.

    Parameters
    ----------
    omop_table_name : str
        Name of the requested OMOP table
    output_frame : str, default pandas
        Type of dataframe to return. Currently supports:
        - pandas dataframe
        - polars dataframe

    Returns
    -------
    pd.DataFrame
        Dataframe with the data contained in the OMOP table
    """

    params = read_params(root_folder / "params.yaml")
    repo_data_folder = root_folder / params["general_params"]["repo_data_folder"]
    filename = f"{repo_data_folder}/population/{omop_table_name}.parquet"
    df = pl.read_parquet(filename)
    if output_frame == "pandas":
        return df.to_pandas()
    elif output_frame == "polars":
        return df
    else:
        raise ValueError("Requested output_frame not supported")


def read_population_clean_table(
    omop_table_name: str, output_frame: str = "pandas"
) -> pd.DataFrame | pl.DataFrame:
    """Reads a file from the set_population stage and returns
    a dataframe with its contents.

    Parameters
    ----------
    omop_table_name : str
        Name of the requested OMOP table
    output_frame : str, default pandas
        Type of dataframe to return. Currently supports:
        - pandas dataframe
        - polars dataframe

    Returns
    -------
    pd.DataFrame
        Dataframe with the data contained in the OMOP table
    """

    params = read_params(root_folder / "params.yaml")
    repo_data_folder = root_folder / params["general_params"]["repo_data_folder"]
    filename = f"{repo_data_folder}/population_clean/{omop_table_name}.parquet"
    df = pl.read_parquet(filename)
    if output_frame == "pandas":
        return df.to_pandas()
    elif output_frame == "polars":
        return df
    else:
        raise ValueError("Requested output_frame not supported")


def read_history_table(
    omop_table_name: str, output_frame: str = "pandas"
) -> pd.DataFrame | pl.DataFrame:
    """Reads a file from the set_history stage and returns
    a dataframe with its contents.

    Parameters
    ----------
    omop_table_name : str
        Name of the requested OMOP table
    output_frame : str, default pandas
        Type of dataframe to return. Currently supports:
        - pandas dataframe
        - polars dataframe

    Returns
    -------
    pd.DataFrame
        Dataframe with the data contained in the OMOP table
    """
    params = read_params(root_folder / "params.yaml")
    repo_data_folder = root_folder / params["general_params"]["repo_data_folder"]
    filename = f"{repo_data_folder}/history/{omop_table_name}.parquet"
    df = pl.read_parquet(filename)
    if output_frame == "pandas":
        return df.to_pandas()
    elif output_frame == "polars":
        return df
    else:
        raise ValueError("Requested output_frame not supported")


# %%
