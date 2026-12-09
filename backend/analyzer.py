
import pandas as pd
import numpy as np


def detect_column_type(series):
    """
    Detect whether a column is numeric or categorical.
    """

    non_missing = series.dropna()

    if len(non_missing) == 0:
        return "unknown"

    converted = pd.to_numeric(non_missing, errors="coerce")

    if converted.notna().all():
        return "numeric"

    return "categorical"


def analyze_dataset(df):
    """
    Analyze dataset structure, missing values,
    column types and statistical properties.
    """

    total_rows, total_columns = df.shape

    total_cells = total_rows * total_columns

    total_missing = int(df.isna().sum().sum())

    missing_percentage = (
        total_missing / total_cells * 100
        if total_cells > 0 else 0
    )

    column_details = []

    for column in df.columns:

        series = df[column]

        missing_count = int(series.isna().sum())

        missing_percent = (
            missing_count / total_rows * 100
            if total_rows > 0 else 0
        )

        column_type = detect_column_type(series)

        details = {
            "name": str(column),
            "type": column_type,
            "missing_count": missing_count,
            "missing_percentage": round(missing_percent, 2),
            "unique_values": int(series.nunique())
        }

        # Numeric column analysis
        if column_type == "numeric":

            numeric_data = pd.to_numeric(
                series, errors="coerce"
            ).dropna()

            if len(numeric_data) > 0:

                q1 = numeric_data.quantile(0.25)
                q3 = numeric_data.quantile(0.75)

                iqr = q3 - q1

                if iqr > 0:
                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr

                    outliers = (
                        (numeric_data < lower) |
                        (numeric_data > upper)
                    ).sum()
                else:
                    outliers = 0

                details.update({
                    "mean": round(float(numeric_data.mean()), 3),
                    "median": round(float(numeric_data.median()), 3),
                    "mode": float(numeric_data.mode().iloc[0]),
                    "std": round(float(numeric_data.std()), 3)
                        if len(numeric_data) > 1 else 0,
                    "skewness": round(float(numeric_data.skew()), 3)
                        if len(numeric_data) > 2 else 0,
                    "outlier_percentage": round(
                        float(outliers / len(numeric_data) * 100), 2
                    )
                })

        # Categorical column analysis
        elif column_type == "categorical":

            modes = series.mode()

            details.update({
                "mode": str(modes.iloc[0]) if not modes.empty else None
            })

        column_details.append(details)

    result = {

        "summary": {
            "total_rows": total_rows,
            "total_columns": total_columns,
            "total_cells": total_cells,
            "total_missing": total_missing,
            "missing_percentage": round(missing_percentage, 2)
        },

        "columns": column_details,

        "missing_columns": [
            item for item in column_details
            if item["missing_count"] > 0
        ]
    }

    return result
