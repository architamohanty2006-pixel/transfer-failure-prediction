import pandas as pd

# Load dataset
df = pd.read_csv("data/train.csv")

# Columns unavailable at job start
leakage_columns = [
    "actual_duration_s",
    "retry_count",
    "partial_bytes_transferred",
    "error_code"
]

# Target column
target = "failed"

# Identifier column
identifier = "job_id"

# Features available at job start
safe_features = [
    col for col in df.columns
    if col not in leakage_columns + [target, identifier]
]

print("Total Columns:", len(df.columns))

print("\nLeakage Columns:")
for col in leakage_columns:
    print(col)

print("\nSafe Features:")
for col in safe_features:
    print(col)

print("\nTarget Column:", target)

print("\nIdentifier Column:", identifier)

print("\nNumber of Safe Features:", len(safe_features))