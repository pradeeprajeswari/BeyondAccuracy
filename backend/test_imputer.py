
import pandas as pd
from imputer import impute_dataset

# Sample dataset
data = {
    "Age": [22, 25, None, 28, 30],
    "Salary": [25000, 35000, 40000, None, 45000],
    "Experience": [1, 3, 4, 5, None],
    "Department": ["IT", "HR", "IT", "HR", "IT"]
}

df = pd.DataFrame(data)

print("ORIGINAL DATASET")
print(df)

# Test mean, median and mode.
configuration = [
    {"column": "Age", "method": "mean"},
    {"column": "Salary", "method": "median"},
    {"column": "Experience", "method": "median"},
]

imputed_df = impute_dataset(df, configuration)

print("\nIMPUTED DATASET")
print(imputed_df)

print("\nMISSING VALUES AFTER IMPUTATION")
print(imputed_df.isnull().sum())

print("\nIMPUTATION TEST COMPLETED")
