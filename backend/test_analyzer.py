
import pandas as pd
from analyzer import analyze_dataset

# Create a sample dataset
data = {
    "Age": [22, 25, None, 28, 30],
    "Salary": [25000, 35000, 40000, None, 45000],
    "Experience": [1, 3, 4, 5, None],
    "Department": ["IT", "HR", "IT", "HR", "IT"]
}

df = pd.DataFrame(data)

# Analyze dataset
result = analyze_dataset(df)

# Display summary
print("\n========== DATASET SUMMARY ==========")

for key, value in result["summary"].items():
    print(f"{key}: {value}")

# Display column details
print("\n========== COLUMN ANALYSIS ==========")

for column in result["columns"]:
    print("\nColumn:", column["name"])

    for key, value in column.items():
        if key != "name":
            print(f"{key}: {value}")

print("\n========== ANALYSIS COMPLETED ==========")
