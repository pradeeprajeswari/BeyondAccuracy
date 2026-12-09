
import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestRegressor


def impute_dataset(df, configuration):
    """
    Impute selected columns using the requested methods.

    Supported methods:
        - mean
        - median
        - mode
        - knn
        - random_forest

    Parameters:
        df: Original pandas DataFrame
        configuration: List of column/method dictionaries

    Example:
        [
            {"column": "Age", "method": "mean"},
            {"column": "Department", "method": "mode"}
        ]

    Returns:
        Imputed pandas DataFrame.
    """

    result = df.copy()

    if not isinstance(configuration, list):
        raise ValueError("Configuration must be a list.")

    for item in configuration:

        column = item.get("column")
        method = str(item.get("method", "")).lower()

        # Validate column.
        if column not in result.columns:
            raise ValueError(
                f"Column '{column}' does not exist."
            )

        # Skip columns without missing values.
        if not result[column].isna().any():
            continue

        # Reject completely empty columns.
        if result[column].isna().all():
            raise ValueError(
                f"Column '{column}' contains only missing values."
            )

        # ----------------------------------
        # MEAN, MEDIAN AND MODE IMPUTATION
        # ----------------------------------

        if method in ["mean", "median", "mode"]:

            if method in ["mean", "median"]:
                if not pd.api.types.is_numeric_dtype(result[column]):
                    raise ValueError(
                        f"{method.title()} imputation requires "
                        f"a numeric column: '{column}'."
                    )

            # Scikit-learn uses most_frequent for mode.
            strategy = (
                "most_frequent"
                if method == "mode"
                else method
            )

            imputer = SimpleImputer(strategy=strategy)

            values = imputer.fit_transform(
                result[[column]]
            )

            missing_mask = result[column].isna()

            result.loc[missing_mask, column] = (
                values[missing_mask.to_numpy(), 0]
            )

        # ----------------------------------
        # KNN IMPUTATION
        # ----------------------------------

        elif method == "knn":

            if not pd.api.types.is_numeric_dtype(result[column]):
                raise ValueError(
                    f"KNN currently supports numeric columns only: "
                    f"'{column}'."
                )

            numeric_df = result.select_dtypes(
                include=[np.number]
            ).copy()

            numeric_df = numeric_df.dropna(
                axis=1,
                how="all"
            )

            if column not in numeric_df.columns:
                raise ValueError(
                    f"Column '{column}' cannot be used for KNN."
                )

            if numeric_df.shape[1] < 2:
                raise ValueError(
                    "KNN requires at least two usable numeric columns."
                )

            imputer = KNNImputer(
                n_neighbors=3
            )

            imputed_array = imputer.fit_transform(
                numeric_df
            )

            imputed_df = pd.DataFrame(
                imputed_array,
                columns=numeric_df.columns,
                index=numeric_df.index
            )

            missing_mask = result[column].isna()

            result.loc[missing_mask, column] = (
                imputed_df.loc[missing_mask, column]
            )

        # ----------------------------------
        # RANDOM FOREST IMPUTATION
        # ----------------------------------

        elif method == "random_forest":

            if not pd.api.types.is_numeric_dtype(result[column]):
                raise ValueError(
                    "Random Forest currently supports "
                    "numeric columns only."
                )

            numeric_df = result.select_dtypes(
                include=[np.number]
            ).copy()

            numeric_df = numeric_df.dropna(
                axis=1,
                how="all"
            )

            if column not in numeric_df.columns:
                raise ValueError(
                    f"Column '{column}' cannot be used "
                    "for Random Forest imputation."
                )

            if numeric_df.shape[1] < 2:
                raise ValueError(
                    "Random Forest requires at least two "
                    "usable numeric columns."
                )

            estimator = RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )

            imputer = IterativeImputer(
                estimator=estimator,
                max_iter=5,
                random_state=42
            )

            imputed_array = imputer.fit_transform(
                numeric_df
            )

            imputed_df = pd.DataFrame(
                imputed_array,
                columns=numeric_df.columns,
                index=numeric_df.index
            )

            missing_mask = result[column].isna()

            result.loc[missing_mask, column] = (
                imputed_df.loc[missing_mask, column]
            )

        # ----------------------------------
        # INVALID METHOD
        # ----------------------------------

        else:
            raise ValueError(
                f"Unsupported imputation method: '{method}'. "
                "Choose mean, median, mode, knn, or random_forest."
            )

    return result
