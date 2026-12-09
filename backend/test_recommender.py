
import numpy as np
import pandas as pd

from analyzer import analyze_dataset
from recommender import recommend_methods

# 1. Generate sample dataset
rng = np.random.default_rng(42)

rows = 120

age = rng.normal(30, 5, rows)
experience = age - 22 + rng.normal(0, 2, rows)

salary = (
    20000
    + experience * 5000
    + rng.normal(0, 3000, rows)
)

department = rng.choice(
    ["IT", "HR", "Finance", "Sales"],
    size=rows
)

df = pd.DataFrame({
    "Age": age,
    "Experience": experience,
    "Salary": salary,
    "Department": department
})

# 2. Introduce missing values
df.loc[rng.choice(rows, 15, replace=False), "Age"] = np.nan

df.loc[rng.choice(rows, 20, replace=False), "Salary"] = np.nan

df.loc[rng.choice(rows, 12, replace=False), "Department"] = np.nan

# 3. Analyze dataset
analysis = analyze_dataset(df)

print("\n========== DATASET ANALYSIS ==========")

print("Total rows:", analysis["summary"]["total_rows"])
print("Total columns:", analysis["summary"]["total_columns"])
print("Total missing:", analysis["summary"]["total_missing"])

# 4. Generate recommendations
recommendations = recommend_methods(df, analysis)

print("\n========== METHOD RECOMMENDATIONS ==========")

for item in recommendations:
    print("\nColumn:", item["column"])
    print("Type:", item["column_type"])
    print("Recommended:", item["recommended_method"])
    print("Candidates:", item["candidate_methods"])
    print("Correlation:", item["max_correlation"])
    print("Confidence:", item["confidence"])

    print("Reasons:")
    for reason in item["reasons"]:
        print("-", reason)

print("\n========== TEST COMPLETED ==========")
