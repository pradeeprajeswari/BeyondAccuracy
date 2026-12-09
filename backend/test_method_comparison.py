
import numpy as np
import pandas as pd

from evaluator import evaluate_methods

# Generate reproducible sample data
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

# Introduce actual missing values
df.loc[rng.choice(rows, 20, replace=False), "Age"] = np.nan

# Compare methods using artificially masked known values
methods = ["mean", "median", "knn", "random_forest"]

results = evaluate_methods(
    df=df,
    column="Age",
    methods=methods,
    test_size=0.20,
    random_state=42
)

print("\n========== IMPUTATION METHOD COMPARISON ==========")
print("Column:", results["column"])
print("Artificially hidden test samples:", results["test_samples"])

for item in results["results"]:
    print("\nMethod:", item["method"])
    print("Status:", item["status"])

    if item["status"] == "success":
        print("MAE:", item["mae"])
        print("RMSE:", item["rmse"])
        print("R2:", item["r2"])
    else:
        print("Message:", item.get("message"))

print("\n========== EXPERIMENT COMPLETED ==========")
