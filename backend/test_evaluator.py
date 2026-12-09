
import pandas as pd
from evaluator import evaluate_methods

data = {
    "Age": [22, 25, None, 28, 30],
    "Salary": [25000, 35000, 40000, None, 45000],
    "Experience": [1, 3, 4, 5, None],
    "Department": ["IT", "HR", "IT", "HR", "IT"]
}

df = pd.DataFrame(data)

# Evaluate numeric imputation methods for Age.
print("\n========== NUMERIC EVALUATION ==========")

numeric_results = evaluate_methods(
    df=df,
    column="Age",
    methods=["mean", "median", "knn", "random_forest"],
    test_size=0.20,
    random_state=42
)

print(numeric_results)

# Evaluate categorical imputation for Department.
print("\n========== CATEGORICAL EVALUATION ==========")

categorical_results = evaluate_methods(
    df=df,
    column="Department",
    methods=["mode"],
    test_size=0.20,
    random_state=42
)

print(categorical_results)

print("\nEVALUATION TEST COMPLETED")
