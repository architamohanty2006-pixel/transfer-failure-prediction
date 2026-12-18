import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from xgboost import XGBClassifier

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline


# 1. LOAD DATA

df = pd.read_csv("data/train.csv")

df["job_start_ts"] = pd.to_datetime(
    df["job_start_ts"], utc=True
)

df = df.sort_values("job_start_ts").reset_index(drop=True)

df["job_start_ts"] = (
    df["job_start_ts"].astype("int64") / 1e9
)


# 2. SELECT FEATURES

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


# 3. TIME-BASED SPLIT

n = len(df)

train_end = int(n * 0.70)
test_start = int(n * 0.85)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_test = X.iloc[test_start:]
y_test = y.iloc[test_start:]


# 4. PREPROCESSING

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


# 5. TRAIN MODEL

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

feature_names = preprocessor.get_feature_names_out()

# X_train_processed = np.asarray(X_train_processed)
# X_test_processed = np.asarray(X_test_processed)

model = XGBClassifier(
    n_estimators=250,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1
)

print("Training XGBoost...")

model.fit(X_train_processed, y_train)

print("Training completed!")


# 6. SHAP EXPLANATION

print("Calculating SHAP values...")

explainer = shap.TreeExplainer(model)

# Use a sample to keep computation manageable
sample = X_test_processed[:500].toarray()

shap_values = explainer.shap_values(sample)


# 7. GLOBAL EXPLANATION

shap.summary_plot(
    shap_values,
    sample,
    feature_names=feature_names,
    show=False
)

plt.tight_layout()

plt.savefig("shap_summary.png")

plt.close()


# 8. FEATURE IMPORTANCE

shap_importance = np.abs(shap_values).mean(axis=0)

shap_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean SHAP Value": shap_importance
})

shap_df = shap_df.sort_values(
    "Mean SHAP Value",
    ascending=False
)

print("\nSHAP FEATURE IMPORTANCE")

print(shap_df.head(15).to_string(index=False))

shap_df.to_csv(
    "shap_importance.csv",
    index=False
)


# 9. INDIVIDUAL PREDICTION

individual_index = 0

shap.plots.waterfall(
    shap.Explanation(
        values=shap_values[individual_index],
        base_values=explainer.expected_value,
        data=sample[individual_index],
        feature_names=feature_names
    ),
    show=False
)

plt.tight_layout()

plt.savefig("individual_prediction_explanation.png")

plt.close()

print("\nSHAP analysis completed!")

print("Generated:")
print("1. shap_summary.png")
print("2. shap_importance.csv")
print("3. individual_prediction_explanation.png")