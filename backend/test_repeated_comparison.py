
import numpy as np
import pandas as pd

from evaluator import evaluate_methods

rng = np.random.default_rng(42)
rows = 200

age = rng.normal(30, 5, rows)
experience = age - 22 + rng.normal(0, 2, rows)

salary = (
    20000
    + experience * 5000
    + rng.normal(0, 3000, rows)
)

df = pd.DataFrame({
    "Age": age,
    "Experience": experience,
    "Salary": salary
})

# Add actual missing values
df.loc[rng.choice(rows, 20, replace=False), "Age"] = np.nan

methods = ["mean", "median", "knn", "random_forest"]

all_results = []

# Repeat evaluation with 10 different random seeds
for seed in range(10):

    result = evaluate_methods(
        df=df,
        column="Age",
        methods=methods,
        test_size=0.20,
        random_state=seed
    )

    for item in result["results"]:

        if item["status"] == "success":

            all_results.append({
                "method": item["method"],
                "mae": item["mae"],
                "rmse": item["rmse"],
                "r2": item["r2"]
            })

# Convert results to DataFrame
results_df = pd.DataFrame(all_results)

# Calculate average metrics
summary = results_df.groupby("method").agg({
    "mae": "mean",
    "rmse": "mean",
    "r2": "mean"
}).round(4)

print("\n========== REPEATED EVALUATION ==========")
print("Number of experiments: 10")
print("\nAverage performance:")
print(summary.sort_values("mae"))

print("\n========== EXPERIMENT COMPLETED ==========")
