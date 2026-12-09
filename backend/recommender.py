
import pandas as pd
import numpy as np


# ==========================================
# 1. FIND MAXIMUM FEATURE CORRELATION
# ==========================================

def get_max_correlation(df, column):
    """
    Find the strongest absolute correlation
    between a target column and other numeric columns.
    """

    numeric_df = df.apply(
        lambda col: pd.to_numeric(col, errors="coerce")
    )

    correlation_matrix = numeric_df.corr()

    if column not in correlation_matrix.columns:
        return 0.0

    correlations = correlation_matrix[column].drop(
        labels=[column], errors="ignore"
    ).dropna()

    if correlations.empty:
        return 0.0

    return float(correlations.abs().max())


# ==========================================
# 2. GENERATE IMPUTATION RECOMMENDATIONS
# ==========================================

def recommend_methods(df, analysis):
    """
    Recommend suitable imputation methods
    based on dataset characteristics.
    """

    recommendations = []

    total_rows = len(df)

    # Process columns containing missing values
    for column_info in analysis["missing_columns"]:

        column = column_info["name"]
        column_type = column_info["type"]

        candidates = []
        reasons = []

        recommended = None

        correlation = 0.0

        # ==================================
        # NUMERIC COLUMN
        # ==================================

        if column_type == "numeric":

            skewness = abs(
                column_info.get("skewness", 0)
            )

            outlier_percentage = column_info.get(
                "outlier_percentage", 0
            )

            correlation = get_max_correlation(
                df, column
            )

            # Basic statistical candidates
            candidates = ["mean", "median"]

            # Select preliminary recommendation
            if skewness <= 0.5 and outlier_percentage < 5:

                recommended = "mean"

                reasons.append(
                    "The distribution is relatively symmetric "
                    "and contains few detected outliers."
                )

            else:

                recommended = "median"

                reasons.append(
                    "The distribution is skewed or contains "
                    "potential outliers. Median is more robust."
                )

            # KNN eligibility
            if total_rows >= 30 and correlation >= 0.5:

                candidates.append("knn")

                reasons.append(
                    "Strong numeric feature relationships "
                    "make KNN worth evaluating."
                )

            else:

                reasons.append(
                    "KNN is not prioritized because the dataset "
                    "is small or feature correlations are weak."
                )

            # Random Forest eligibility
            if total_rows >= 100 and correlation >= 0.3:

                candidates.append("random_forest")

                reasons.append(
                    "The dataset has sufficient observations "
                    "and feature relationships for Random Forest evaluation."
                )

            else:

                reasons.append(
                    "Random Forest is not prioritized because "
                    "the dataset size or feature relationships "
                    "are insufficient."
                )

        # ==================================
        # CATEGORICAL COLUMN
        # ==================================

        elif column_type == "categorical":

            recommended = "mode"

            candidates = ["mode"]

            reasons.append(
                "Mode is suitable for categorical data because "
                "it replaces missing values with the most frequent category."
            )

        # ==================================
        # UNKNOWN COLUMN TYPE
        # ==================================

        else:

            recommended = None

            reasons.append(
                "The column type could not be identified. "
                "Manual inspection is recommended."
            )

        # ==================================
        # STORE RECOMMENDATION
        # ==================================

        recommendations.append({

            "column": column,

            "column_type": column_type,

            "recommended_method": recommended,

            "candidate_methods": candidates,

            "reasons": reasons,

            "max_correlation": round(correlation, 3),

            "confidence": "provisional"

        })

    return recommendations


# ==========================================
# 3. DISPLAY RECOMMENDATIONS
# ==========================================

def print_recommendations(recommendations):
    """
    Print recommendation results in readable format.
    """

    print("\n========== IMPUTATION RECOMMENDATIONS ==========")

    for item in recommendations:

        print("\nColumn:", item["column"])

        print("Column Type:", item["column_type"])

        print(
            "Recommended Method:",
            item["recommended_method"]
        )

        print(
            "Candidate Methods:",
            ", ".join(item["candidate_methods"])
        )

        print(
            "Maximum Correlation:",
            item["max_correlation"]
        )

        print("Reasons:")

        for reason in item["reasons"]:

            print(" -", reason)

    print("\n========== RECOMMENDATION COMPLETED ==========")
