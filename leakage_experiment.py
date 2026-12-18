
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score

# 1. Load dataset
df = pd.read_csv("data/train.csv")

# 2. Define columns
leakage_columns = [
    "actual_duration_s",
    "retry_count",
    "partial_bytes_transferred",
    "error_code"
]

target = "failed"
identifier = "job_id"

# 3. Create feature sets
clean_features = [
    col for col in df.columns
    if col not in leakage_columns + [target, identifier]
]

leaky_features = clean_features + leakage_columns

# 4. Convert timestamp into numerical format
df["job_start_ts"] = (
    pd.to_datetime(df["job_start_ts"], utc=True)
    .astype("int64") / 1e9
)

# 5. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    df,
    df[target],
    test_size=0.2,
    random_state=42,
    stratify=df[target]
)

# 6. Function to train and evaluate
def train_model(features, model_name):

    X_train_part = X_train[features]
    X_test_part = X_test[features]

    # Identify numerical and categorical columns
    numerical = X_train_part.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical = X_train_part.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    # Preprocessing
    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numerical),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical)
    ])

    # Model pipeline
    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ])

    # Train
    model.fit(X_train_part, y_train)

    # Predict
    probabilities = model.predict_proba(X_test_part)[:, 1]
    predictions = model.predict(X_test_part)

    # Evaluate
    auc = roc_auc_score(y_test, probabilities)
    accuracy = accuracy_score(y_test, predictions)

    print("\n", model_name)
    print("AUC:", round(auc, 4))
    print("Accuracy:", round(accuracy, 4))

    return auc


# 7. Train clean model
clean_auc = train_model(
    clean_features,
    "CLEAN MODEL"
)

# 8. Train leaky model
leaky_auc = train_model(
    leaky_features,
    "LEAKY MODEL"
)

# 9. Compare
print("\n----- FINAL COMPARISON -----")

print("Clean Model AUC:", round(clean_auc, 4))
print("Leaky Model AUC:", round(leaky_auc, 4))

print("AUC Difference:", round(leaky_auc - clean_auc, 4))
