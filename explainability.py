
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from xgboost import XGBClassifier

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score


# =====================================
# 1. LOAD DATA
# =====================================

df = pd.read_csv("data/train.csv")

df["job_start_ts"] = pd.to_datetime(
    df["job_start_ts"], utc=True
)

df = df.sort_values("job_start_ts").reset_index(drop=True)

df["job_start_ts"] = (
    df["job_start_ts"].astype("int64") / 1e9
)


# =====================================
# 2. SELECT SAFE FEATURES
# =====================================

leakage_columns = [
    "actual_duration_s",
    "retry_count",
    "partial_bytes_transferred",
    "error_code"
]

X = df.drop(
    columns=leakage_columns + ["failed", "job_id"]
)

y = df["failed"]


# =====================================
# 3. TIME-BASED SPLIT
# =====================================

n = len(df)

train_end = int(n * 0.70)
test_start = int(n * 0.85)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_test = X.iloc[test_start:]
y_test = y.iloc[test_start:]


# =====================================
# 4. PREPROCESSING
# =====================================

numerical = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

preprocessor = ColumnTransformer([
    (
        "num",
        SimpleImputer(strategy="median"),
        numerical
    ),
    (
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]),
        categorical
    )
])


# =====================================
# 5. TRAIN MODEL
# =====================================

model = Pipeline([
    ("preprocessing", preprocessor),

    ("classifier", XGBClassifier(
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

print("Training model...")

model.fit(X_train, y_train)

print("Model training completed!")


# =====================================
# 6. BASELINE PERFORMANCE
# =====================================

baseline_predictions = model.predict_proba(X_test)[:, 1]

baseline_auc = roc_auc_score(
    y_test,
    baseline_predictions
)

print("\nBaseline AUC:", round(baseline_auc, 4))


# =====================================
# 7. PERMUTATION IMPORTANCE
# =====================================

print("\nCalculating feature importance...")

importance = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="roc_auc",
    n_repeats=5,
    random_state=42,
    n_jobs=1
)

importance_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": importance.importances_mean
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")

print(importance_df.to_string(index=False))


# =====================================
# 8. VISUALIZATION
# =====================================

top_features = importance_df.head(10)

plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Decrease in ROC-AUC")
plt.ylabel("Features")

plt.title("Top 10 Important Features")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig("feature_importance.png")

plt.show()


# =====================================
# 9. SAVE RESULTS
# =====================================

importance_df.to_csv(
    "feature_importance.csv",
    index=False
)

print("\nFeature importance saved successfully!")
