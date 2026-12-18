import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import roc_auc_score, accuracy_score

# =====================================
# 1. LOAD DATASET
# =====================================

df = pd.read_csv("data/train.csv")

df["job_start_ts"] = pd.to_datetime(
    df["job_start_ts"], utc=True
)

# Convert timestamp into numerical format
df["job_start_ts"] = (
    df["job_start_ts"].astype("int64") / 1e9
)

target = "failed"

# Remove leakage columns and identifier
leakage_columns = [
    "actual_duration_s",
    "retry_count",
    "partial_bytes_transferred",
    "error_code"
]

drop_columns = leakage_columns + [target, "job_id"]

X = df.drop(columns=drop_columns)
y = df[target]

# =====================================
# 2. IDENTIFY FEATURE TYPES
# =====================================

numerical = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

# =====================================
# 3. PREPROCESSING
# =====================================

def create_preprocessor(scale=False):

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("num", numerical_pipeline, numerical),
        ("cat", categorical_pipeline, categorical)
    ])


# =====================================
# 4. DEFINE MODELS
# =====================================

models = {

    "Logistic Regression": Pipeline([
        ("preprocessing", create_preprocessor(scale=True)),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Random Forest": Pipeline([
        ("preprocessing", create_preprocessor()),
        ("model", RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "XGBoost": Pipeline([
        ("preprocessing", create_preprocessor()),
        ("model", XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        ))
    ])
}


# =====================================
# 5. VALIDATION SPLITS
# =====================================

# Random split
random_train, random_test = train_test_split(
    np.arange(len(df)),
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Time-based split
time_order = np.argsort(df["job_start_ts"].values)

cutoff = int(len(df) * 0.8)

time_train = time_order[:cutoff]
time_test = time_order[cutoff:]

# Tenant-based split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

tenant_train, tenant_test = next(
    splitter.split(X, y, groups=df["tenant_id"])
)

splits = {
    "Random": (random_train, random_test),
    "Time-based": (time_train, time_test),
    "Tenant-based": (tenant_train, tenant_test)
}


# =====================================
# 6. TRAIN AND EVALUATE
# =====================================

results = []

for split_name, (train_idx, test_idx) in splits.items():

    print("\n==============================")
    print(split_name, "VALIDATION")
    print("==============================")

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    for model_name, model in models.items():

        print("\nTraining:", model_name)

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]

        predictions = (probabilities >= 0.5).astype(int)

        auc = roc_auc_score(y_test, probabilities)

        accuracy = accuracy_score(y_test, predictions)

        # Preliminary cost using 0.5 threshold
        false_negatives = np.sum(
            (y_test == 1) & (predictions == 0)
        )

        false_positives = np.sum(
            (y_test == 0) & (predictions == 1)
        )

        cost = (20 * false_negatives) + (2 * false_positives)

        print("AUC:", round(auc, 4))
        print("Accuracy:", round(accuracy, 4))
        print("Expected total cost:", cost)

        results.append({
            "Validation": split_name,
            "Model": model_name,
            "AUC": auc,
            "Accuracy": accuracy,
            "Total Cost": cost
        })


# =====================================
# 7. FINAL COMPARISON
# =====================================

results_df = pd.DataFrame(results)

print("\n\n========== FINAL RESULTS ==========")

print(results_df.to_string(index=False))

results_df.to_csv(
    "model_results.csv",
    index=False
)

print("\nResults saved to model_results.csv")