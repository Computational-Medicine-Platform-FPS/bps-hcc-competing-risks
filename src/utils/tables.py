"""This script contains functions that help with OMOP tables processing."""

# %%
import pandas as pd
import polars as pl


# %%
def get_date_columns(df: pl.DataFrame | pd.DataFrame) -> tuple:
    """Try to retrieve date columns from an OMOP table.
    Raise an error if not found.

    Parameters
    ----------
    df : pl.DataFrame | pd.DataFrame
        OMOP table

    Returns
    -------
    start_date_col : str
        Name of the column with the start dates
    end_date_col : str
        Name of the column with the end dates
    """
    # Most tables just have a '*_datetime' columns
    if any("start_date" in col for col in df.columns):
        start_date_col = next(col for col in df.columns if col.endswith("start_date"))
        end_date_col = next(col for col in df.columns if col.endswith("end_date"))
    # others might have a single field '*_datetime'
    elif any("_date" in col for col in df.columns):
        start_date_col = next(col for col in df.columns if col.endswith("_date"))
        end_date_col = next(col for col in df.columns if col.endswith("_date"))
    else:
        raise IndexError("Date columns not found")

    return start_date_col, end_date_col


# %%
def getfilter_between_start_end(
    df: pl.DataFrame | pd.DataFrame,
    start_date: str,
    end_date: str,
) -> tuple:
    """Return an expression that will retrieve records from an OMOP table that occur between
    a provided the beginning of a starting year_date the end_date, both included.

    Parameters
    ----------
    df : pd.DataFrame
        OMOP table to filter
    start_date : str
        Limiting starting date. i.e. All records starting before this will be removed
    end_date : str
        Limiting ending date. i.e. All records ending after this will be removed

    Returns
    -------
    filter_start : pl.Expr
        Expression to get only records that happened after the start_date
    filter_start : pl.Expr
        Expression to get only records that happened before the end_date
    """
    # Make sure the date has the format %YYYY-%MM-%DD
    try:
        start_date = pd.to_datetime(start_date, format="%Y-%m-%d", errors="raise")
    except (ValueError, pd.errors.ParserError) as e:
        raise ValueError(
            f"Invalid date format: '{start_date}' must be in YYYY-MM-DD format"
        ) from e
    try:
        end_date = pd.to_datetime(end_date, format="%Y-%m-%d", errors="raise")
    except (ValueError, pd.errors.ParserError) as e:
        raise ValueError(
            f"Invalid date format: '{end_date}' must be in YYYY-MM-DD format"
        ) from e

    # Retrieve the name of columns
    start_date_col, _end_date_col = get_date_columns(df)
    # Define start and end condition to filter the dataframe
    filter_start = pl.col(start_date_col) >= start_date
    filter_end = pl.col(start_date_col) <= end_date
    # Return the combined and condition
    return filter_start, filter_end


# %%
def getfilter_type_concept(
    df: pl.DataFrame | pd.DataFrame,
    protected_type_concept: list,
) -> pl.Expr:
    """Return an expression that will retrieve records from an OMOP table that have a
    selected type_concept_id.

    Parameters
    ----------
    df : pl.DataFrame | pd.DataFrame
        OMOP table to filter
    protected_type_concept : list
        Type_concept codes that will be kept

    Returns
    -------
    pl.Expr
        Expression to be used on a polars dataframe
    """
    # Retrieve column that ends with type_concept_id
    try:
        type_concept_col = next(
            col for col in df.columns if col.endswith("type_concept_id")
        )
    except StopIteration as e:
        raise IndexError("`type_concept_id` column not found.") from e

    return pl.col(type_concept_col).is_in(protected_type_concept)


# %%
def add_concept_name_column(
    df: pl.DataFrame | pd.DataFrame,
    concept_id_column: str,
    concept: pl.DataFrame | pd.DataFrame,
    output_frame: str = "pandas",
) -> pl.DataFrame | pd.DataFrame:
    """Add concept name column by joining with concept reference table.

    Parameters
    ----------
    df : pl.DataFrame or pd.DataFrame
        Input dataframe containing concept_id column.
    concept_id_column : str
        Name of the concept_id column in df. Must contain "concept_id" substring.
    concept : pl.DataFrame or pd.DataFrame
        Reference dataframe with concept_id and concept_name columns.
    output_frame : {"pandas", "polars"}, default "pandas"
        Format of returned dataframe.

    Returns
    -------
    pl.DataFrame or pd.DataFrame
        Input dataframe with added concept_name column.

    Raises
    ------
    ValueError
        If concept_id_column doesn't contain "concept_id" or output_frame is invalid.
    """
    # Transform from pandas if needed
    if isinstance(df, pd.DataFrame):
        df = pl.from_pandas(df)
    if isinstance(concept, pd.DataFrame):
        concept = pl.from_pandas(concept)

    # Build the column names
    if "concept_id" in concept_id_column:
        concept_name_columm = concept_id_column.replace("concept_id", "concept_name")
    else:
        raise ValueError(
            f"Column '{concept_id_column}' is not a valid concept_id column"
        )

    # Merge with concept to retrieve the name
    df = df.join(
        concept.select(["concept_id", "concept_name"]),
        left_on=concept_id_column,
        right_on="concept_id",
        how="left",
    ).rename({"concept_name": concept_name_columm})

    # Return with appropriate dataframe
    if output_frame == "pandas":
        return df.to_pandas()
    elif output_frame == "polars":
        return df
    else:
        raise ValueError(
            f"Requested output_frame '{output_frame}' not supported. Use 'pandas' or 'polars'."
        )
