
import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    f1_score
)

from imputer import impute_dataset


def evaluate_methods(
    df,
    column,
    methods,
    test_size=0.20,
    random_state=42
):
    """
    Evaluate imputation methods by hiding known values.

    Parameters:
        df: Original DataFrame
        column: Column to evaluate
        methods: List such as ["mean", "median", "knn"]
        test_size: Fraction of known values to hide
        random_state: Ensures reproducible masking

    Returns:
        Dictionary containing evaluation metrics.
    """

    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    original_values = df[column]
    known_indices = original_values.dropna().index.tolist()

    if len(known_indices) < 3:
        raise ValueError(
            f"Not enough known values to evaluate '{column}'. "
            "At least 3 known values are required."
        )

    # Select the same test rows for every method.
    rng = np.random.default_rng(random_state)

    test_count = max(1, int(round(len(known_indices) * test_size)))
    test_count = min(test_count, len(known_indices) - 2)

    test_indices = rng.choice(
        known_indices,
        size=test_count,
        replace=False
    ).tolist()

    # Save the original hidden values as ground truth.
    actual_values = original_values.loc[test_indices].copy()

    # Hide those values in a temporary dataset.
    masked_df = df.copy()
    masked_df.loc[test_indices, column] = np.nan

    is_numeric = pd.api.types.is_numeric_dtype(original_values)

    results = []

    for method in methods:

        method = method.lower()

        try:
            # Categorical columns support mode only in this version.
            if not is_numeric and method != "mode":
                results.append({
                    "column": column,
                    "method": method,
                    "status": "not_supported",
                    "message": "Categorical evaluation currently supports mode only."
                })
                continue

            # Impute the masked dataset.
            imputed_df = impute_dataset(
                masked_df,
                [{"column": column, "method": method}]
            )

            predicted_values = imputed_df.loc[
                test_indices, column
            ]

            if predicted_values.isna().any():
                raise ValueError(
                    "The method could not estimate all hidden values."
                )

            if is_numeric:
                actual_numeric = actual_values.astype(float)
                predicted_numeric = predicted_values.astype(float)

                mae = mean_absolute_error(
                    actual_numeric,
                    predicted_numeric
                )

                rmse = np.sqrt(
                    mean_squared_error(
                        actual_numeric,
                        predicted_numeric
                    )
                )

                # R2 needs at least two test observations.
                r2 = (
                    r2_score(actual_numeric, predicted_numeric)
                    if len(actual_numeric) >= 2
                    else None
                )

                results.append({
                    "column": column,
                    "method": method,
                    "status": "success",
                    "test_samples": len(test_indices),
                    "mae": round(float(mae), 4),
                    "rmse": round(float(rmse), 4),
                    "r2": round(float(r2), 4) if r2 is not None else None,
                    "accuracy": None,
                    "f1_score": None
                })

            else:
                actual_categorical = actual_values.astype(str)
                predicted_categorical = predicted_values.astype(str)

                accuracy = accuracy_score(
                    actual_categorical,
                    predicted_categorical
                )

                f1 = f1_score(
                    actual_categorical,
                    predicted_categorical,
                    average="macro",
                    zero_division=0
                )

                results.append({
                    "column": column,
                    "method": method,
                    "status": "success",
                    "test_samples": len(test_indices),
                    "mae": None,
                    "rmse": None,
                    "r2": None,
                    "accuracy": round(float(accuracy), 4),
                    "f1_score": round(float(f1), 4)
                })

        except Exception as error:
            results.append({
                "column": column,
                "method": method,
                "status": "failed",
                "message": str(error)
            })

    return {
        "column": column,
        "test_samples": len(test_indices),
        "results": results
    }
