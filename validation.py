import pandas as pd

from sklearn.model_selection import GroupShuffleSplit

# 1. Load dataset
df = pd.read_csv("data/train.csv")

# 2. Convert timestamp
df["job_start_ts"] = pd.to_datetime(
    df["job_start_ts"],
    utc=True
)

# ==================================
# A. TIME-BASED VALIDATION
# ==================================

# Sort according to date
df = df.sort_values("job_start_ts")

# Find 80% cutoff
cutoff = int(len(df) * 0.8)

# Divide into training and testing
train_time = df.iloc[:cutoff]
test_time = df.iloc[cutoff:]

print("\nTIME-BASED VALIDATION")

print("Training records:", len(train_time))
print("Testing records:", len(test_time))

print("Training date range:")
print(train_time["job_start_ts"].min())
print(train_time["job_start_ts"].max())

print("Testing date range:")
print(test_time["job_start_ts"].min())
print(test_time["job_start_ts"].max())


# ==================================
# B. TENANT-BASED VALIDATION
# ==================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(
        df,
        groups=df["tenant_id"]
    )
)

train_tenant = df.iloc[train_idx]
test_tenant = df.iloc[test_idx]

print("\nTENANT-BASED VALIDATION")

print("Training records:", len(train_tenant))
print("Testing records:", len(test_tenant))

print(
    "Training tenants:",
    train_tenant["tenant_id"].nunique()
)

print(
    "Testing tenants:",
    test_tenant["tenant_id"].nunique()
)

# Check overlap
overlap = set(train_tenant["tenant_id"]) & set(
    test_tenant["tenant_id"]
)

print("Common tenants:", len(overlap))