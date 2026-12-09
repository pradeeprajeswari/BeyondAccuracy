
import json
from io import BytesIO

import numpy as np
import pandas as pd

from analyzer import detect_column_type
from flask import Flask, jsonify, request
from flask_cors import CORS

from analyzer import analyze_dataset
from recommender import recommend_methods
from imputer import impute_dataset
from evaluator import evaluate_methods


# --------------------------------------------------
# FLASK APPLICATION
# --------------------------------------------------

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def clean_value(value):
    """Convert pandas/numpy values into JSON-safe values."""

    if pd.isna(value):
        return None

    if isinstance(value, np.generic):
        return value.item()

    return value


def build_preview(df, limit=10):
    """Build a small dataset preview for the frontend."""

    preview_df = df.head(limit)

    rows = [
        [clean_value(value) for value in row]
        for row in preview_df.itertuples(index=False, name=None)
    ]

    return {
        "columns": [str(column) for column in preview_df.columns],
        "rows": rows
    }


def calculate_summary(original_df, imputed_df, configuration):
    """Calculate before-and-after missing value statistics."""

    original_missing = int(original_df.isna().sum().sum())
    remaining_missing = int(imputed_df.isna().sum().sum())

    imputed_cells = original_missing - remaining_missing

    return {
        "original_missing": original_missing,
        "imputed_cells": imputed_cells,
        "remaining_missing": remaining_missing,
        "columns_processed": len(configuration)
    }


def build_comparison(original_df, imputed_df, configuration):
    """Build column-level before-and-after comparison."""

    comparison = []

    for item in configuration:

        column = item["column"]

        missing_before = int(original_df[column].isna().sum())
        missing_after = int(imputed_df[column].isna().sum())

        comparison.append({
            "column": column,
            "missing_before": missing_before,
            "missing_after": missing_after,
            "method": item["method"]
        })

    return comparison


def evaluate_configuration(df, configuration):
    """
    Evaluate each selected method using artificially masked
    known values.

    Evaluation failures do not prevent actual imputation.
    """

    evaluation_results = []

    for item in configuration:

        column = item["column"]
        method = item["method"]

        try:
            result = evaluate_methods(
                df=df,
                column=column,
                methods=[method],
                test_size=0.20,
                random_state=42
            )

            evaluation_results.append(result)

        except Exception as error:

            evaluation_results.append({
                "column": column,
                "test_samples": 0,
                "results": [{
                    "column": column,
                    "method": method,
                    "status": "insufficient_data",
                    "message": str(error)
                }]
            })

    return evaluation_results


def aggregate_metrics(evaluation_results):
    """
    Aggregate available numeric evaluation metrics.

    The frontend's accuracy field is labelled Prediction Accuracy.
    We leave it as None because this application does not currently
    run a separate downstream prediction model.
    """

    mae_values = []
    rmse_values = []
    r2_values = []

    for evaluation in evaluation_results:

        for result in evaluation.get("results", []):

            if result.get("status") != "success":
                continue

            if result.get("mae") is not None:
                mae_values.append(result["mae"])

            if result.get("rmse") is not None:
                rmse_values.append(result["rmse"])

            if result.get("r2") is not None:
                r2_values.append(result["r2"])

    return {
        "mae": round(float(np.mean(mae_values)), 4)
        if mae_values else None,

        "rmse": round(float(np.mean(rmse_values)), 4)
        if rmse_values else None,

        "r2": round(float(np.mean(r2_values)), 4)
        if r2_values else None,

        "accuracy": None
    }


# --------------------------------------------------
# HEALTH CHECK ROUTE
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health_check():

    return jsonify({
        "status": "success",
        "message": "BeyondAccuracy backend is running!",
        "project": "Intelligent Missing Data Imputation System"
    })


# --------------------------------------------------
# MAIN IMPUTATION ROUTE
# --------------------------------------------------

@app.route("/impute", methods=["POST"])
def impute():

    try:

        # ------------------------------------------
        # 1. CHECK UPLOADED FILE
        # ------------------------------------------

        if "file" not in request.files:

            return jsonify({
                "error": "CSV file was not provided."
            }), 400

        file = request.files["file"]

        if not file.filename:

            return jsonify({
                "error": "Please select a CSV file."
            }), 400

        if not file.filename.lower().endswith(".csv"):

            return jsonify({
                "error": "Only CSV files are supported."
            }), 400

        # ------------------------------------------
        # 2. READ CONFIGURATION
        # ------------------------------------------

        configuration_text = request.form.get("configuration")

        if not configuration_text:

            return jsonify({
                "error": "Imputation configuration is missing."
            }), 400

        try:
            configuration = json.loads(configuration_text)

        except json.JSONDecodeError:

            return jsonify({
                "error": "Invalid configuration JSON."
            }), 400

        if not isinstance(configuration, list) or not configuration:

            return jsonify({
                "error": "Select at least one column and method."
            }), 400

        # ------------------------------------------
        # 3. READ CSV DATASET
        # ------------------------------------------

        try:

            df = pd.read_csv(
                BytesIO(file.read()),
                encoding="utf-8-sig"
            )

        except UnicodeDecodeError:

            file.stream.seek(0)

            df = pd.read_csv(
                file.stream,
                encoding="latin-1"
            )

        except pd.errors.EmptyDataError:

            return jsonify({
                "error": "The uploaded CSV file is empty."
            }), 400

        if df.empty:

            return jsonify({
                "error": "The uploaded CSV has no data rows."
            }), 400

        if len(df.columns) == 0:

            return jsonify({
                "error": "No columns were found in the CSV."
            }), 400

        if df.columns.duplicated().any():

            return jsonify({
                "error": "Duplicate column names are not supported. Rename them and upload again."
            }), 400

        # Normalize blank strings and whitespace-only cells
        # into missing values.
        df = df.replace(r"^\s*$", np.nan, regex=True)

        original_df = df.copy()

        # ------------------------------------------
        # 4. VALIDATE CONFIGURATION
        # ------------------------------------------

        allowed_methods = {
            "mean",
            "median",
            "mode",
            "knn",
            "random_forest"
        }

        validated_configuration = []
        selected_columns = set()

        for item in configuration:

            if not isinstance(item, dict):

                return jsonify({
                    "error": "Each configuration entry must contain a column and method."
                }), 400

            column = item.get("column")
            method = str(item.get("method", "")).lower()

            if not isinstance(column, str) or not column:

                return jsonify({
                    "error": "Invalid column name in configuration."
                }), 400

            if column not in df.columns:

                return jsonify({
                    "error": f"Column '{column}' does not exist in the uploaded CSV."
                }), 400

            if method not in allowed_methods:

                return jsonify({
                    "error": f"Unsupported method '{method}'."
                }), 400

            # Validate method compatibility with column type
            column_type = detect_column_type(df[column])

            if column_type == "categorical" and method != "mode":

                return jsonify({
                    "error": (
                        f"Method '{method}' is not supported for "
                        f"categorical column '{column}'. "
                        "Please use mode imputation."
                    )
                }), 400

            if column_type == "unknown":

                return jsonify({
                    "error": (
                        f"Column '{column}' has no usable values "
                        "for type detection."
                    )
                }), 400

            if column in selected_columns:

                return jsonify({
                    "error": f"Column '{column}' was selected more than once."
                }), 400

            if not df[column].isna().any():

                return jsonify({
                    "error": f"Column '{column}' has no missing values."
                }), 400

            selected_columns.add(column)

            validated_configuration.append({
                "column": column,
                "method": method
            })

        # ------------------------------------------
        # 5. ANALYZE DATASET
        # ------------------------------------------

        analysis = analyze_dataset(original_df)

        # ------------------------------------------
        # 6. GENERATE RECOMMENDATIONS
        # ------------------------------------------

        recommendations = recommend_methods(
            original_df,
            analysis
        )

        # ------------------------------------------
        # 7. EVALUATE SELECTED METHODS
        # ------------------------------------------

        evaluation_results = evaluate_configuration(
            original_df,
            validated_configuration
        )

        metrics = aggregate_metrics(
            evaluation_results
        )

        # ------------------------------------------
        # 8. APPLY IMPUTATION
        # ------------------------------------------

        imputed_df = impute_dataset(
            original_df,
            validated_configuration
        )

        # ------------------------------------------
        # 9. BUILD SUMMARY
        # ------------------------------------------

        summary = calculate_summary(
            original_df,
            imputed_df,
            validated_configuration
        )

        # ------------------------------------------
        # 10. BUILD COMPARISON
        # ------------------------------------------

        comparison = build_comparison(
            original_df,
            imputed_df,
            validated_configuration
        )

        # ------------------------------------------
        # 11. BUILD PREVIEW
        # ------------------------------------------

        preview = build_preview(
            imputed_df,
            limit=10
        )

        # ------------------------------------------
        # 12. GENERATE IMPUTED CSV
        # ------------------------------------------

        csv_content = imputed_df.to_csv(index=False)

        # ------------------------------------------
        # 13. BUILD METHOD LIST
        # ------------------------------------------

        methods = validated_configuration

        # ------------------------------------------
        # 14. SEND RESPONSE TO FRONTEND
        # ------------------------------------------

        response = {

            "status": "success",

            "summary": summary,

            "methods": methods,

            "comparison": comparison,

            "preview": preview,

            "metrics": metrics,

            "csv_content": csv_content,

            # Additional information for future dashboard improvements.
            "analysis": analysis,

            "recommendations": recommendations,

            "evaluation": evaluation_results

        }

        return jsonify(response), 200

    except ValueError as error:

        return jsonify({
            "error": str(error)
        }), 400

    except Exception as error:

        app.logger.exception("Imputation processing failed.")

        return jsonify({
            "error": f"Backend processing failed: {str(error)}"
        }), 500


# --------------------------------------------------
# RUN SERVER
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
