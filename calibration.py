
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from xgboost import XGBClassifier

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.calibration import calibration_curve


# =====================================
# 1. LOAD DATA
# =====================================

df = pd.read_csv("data/train.csv")

df["job_start_ts"] = pd.to_datetime(
    df["job_start_ts"], utc=True
)

df = df.sort_values("job_start_ts").reset_index(drop=True)

# Convert timestamp to numerical value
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
# 3. CHRONOLOGICAL SPLIT
# =====================================

n = len(df)

train_end = int(n * 0.70)
cal_end = int(n * 0.85)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_cal = X.iloc[train_end:cal_end]
y_cal = y.iloc[train_end:cal_end]

X_test = X.iloc[cal_end:]
y_test = y.iloc[cal_end:]

print("Training records:", len(X_train))
print("Calibration records:", len(X_cal))
print("Testing records:", len(X_test))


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
# 5. TRAIN XGBOOST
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

print("\nTraining XGBoost...")

model.fit(X_train, y_train)


# =====================================
# 6. CALIBRATION
# =====================================

raw_cal_probs = model.predict_proba(X_cal)[:, 1]

# Convert probabilities into logits
eps = 1e-6

cal_logits = np.log(
    np.clip(raw_cal_probs, eps, 1-eps) /
    (1 - np.clip(raw_cal_probs, eps, 1-eps))
).reshape(-1, 1)

# Train Platt scaling model
calibrator = LogisticRegression()

calibrator.fit(cal_logits, y_cal)

print("Calibration completed!")
import joblib

# Save trained model and calibrator

artifacts = {
    "model": model,
    "calibrator": calibrator,
    "feature_columns": X.columns.tolist()
}

joblib.dump(
    artifacts,
    "model_artifacts.joblib"
)

print("Model artifacts saved successfully!")


# =====================================
# 7. TEST PREDICTIONS
# =====================================

raw_test_probs = model.predict_proba(X_test)[:, 1]

test_logits = np.log(
    np.clip(raw_test_probs, eps, 1-eps) /
    (1 - np.clip(raw_test_probs, eps, 1-eps))
).reshape(-1, 1)

calibrated_probs = calibrator.predict_proba(
    test_logits
)[:, 1]


# =====================================
# 8. BRIER SCORE
# =====================================

raw_brier = brier_score_loss(
    y_test, raw_test_probs
)

cal_brier = brier_score_loss(
    y_test, calibrated_probs
)

print("\nBRIER SCORE")

print("Before calibration:", round(raw_brier, 5))
print("After calibration:", round(cal_brier, 5))


# =====================================
# 9. EXPECTED CALIBRATION ERROR
# =====================================

def calculate_ece(y_true, probabilities, bins=10):

    ece = 0

    bin_edges = np.linspace(0, 1, bins + 1)

    for i in range(bins):

        lower = bin_edges[i]
        upper = bin_edges[i + 1]

        if i == bins - 1:
            mask = (
                (probabilities >= lower) &
                (probabilities <= upper)
            )
        else:
            mask = (
                (probabilities >= lower) &
                (probabilities < upper)
            )

        if mask.sum() == 0:
            continue

        confidence = probabilities[mask].mean()

        actual_rate = y_true.iloc[
            np.where(mask)[0]
        ].mean()

        ece += (
            mask.sum() / len(y_true)
        ) * abs(confidence - actual_rate)

    return ece


raw_ece = calculate_ece(
    y_test.reset_index(drop=True),
    raw_test_probs
)

cal_ece = calculate_ece(
    y_test.reset_index(drop=True),
    calibrated_probs
)

print("\nEXPECTED CALIBRATION ERROR")

print("Before calibration:", round(raw_ece, 5))
print("After calibration:", round(cal_ece, 5))


# =====================================
# 10. RELIABILITY PLOT
# =====================================

raw_fraction, raw_mean = calibration_curve(
    y_test,
    raw_test_probs,
    n_bins=10,
    strategy="uniform"
)

cal_fraction, cal_mean = calibration_curve(
    y_test,
    calibrated_probs,
    n_bins=10,
    strategy="uniform"
)

plt.figure(figsize=(8, 6))

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.plot(
    raw_mean,
    raw_fraction,
    marker="o",
    label="Before Calibration"
)

plt.plot(
    cal_mean,
    cal_fraction,
    marker="o",
    label="After Calibration"
)

plt.xlabel("Predicted Probability")
plt.ylabel("Actual Failure Rate")

plt.title("Model Reliability Diagram")

plt.legend()
plt.grid()

plt.savefig("reliability_plot.png")

plt.show()

print("\nReliability plot saved successfully!")

# =====================================
# 11. COST-BASED DECISION SYSTEM
# =====================================

MISS_COST = 20
FALSE_ALARM_COST = 2
REVIEW_COST = 4

# Calculate expected cost for each action

ok_cost = MISS_COST * calibrated_probs

alert_cost = FALSE_ALARM_COST * (1 - calibrated_probs)

review_cost = np.full(
    len(calibrated_probs),
    REVIEW_COST
)

# Select action with minimum expected cost

cost_matrix = np.column_stack([
    ok_cost,
    alert_cost,
    review_cost
])

actions = np.argmin(cost_matrix, axis=1)

decision_labels = {
    0: "OK",
    1: "ALERT",
    2: "REVIEW"
}

decisions = [
    decision_labels[action]
    for action in actions
]

# Display decision distribution

print("\nCOST-BASED DECISIONS")

decision_counts = pd.Series(decisions).value_counts()

print(decision_counts)

# Calculate total business cost

actual_costs = np.where(
    actions == 0,
    np.where(y_test.to_numpy() == 1, MISS_COST, 0),

    np.where(
        actions == 1,
        np.where(y_test.to_numpy() == 0, FALSE_ALARM_COST, 0),
        REVIEW_COST
    )
)

print(
    "\nTotal Business Cost:",
    actual_costs.sum()
)

print(
    "Average Cost Per Job:",
    round(actual_costs.mean(), 4)
)

# Save predictions

decision_results = pd.DataFrame({
    "Actual Failure": y_test.to_numpy(),
    "Failure Probability": calibrated_probs,
    "Decision": decisions
})

decision_results.to_csv(
    "decision_results.csv",
    index=False
)

print("\nDecision results saved successfully!")
