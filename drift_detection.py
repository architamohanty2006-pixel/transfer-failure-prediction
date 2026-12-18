
import pandas as pd
import numpy as np

# =====================================
# 1. LOAD DATA
# =====================================

df = pd.read_csv("data/train.csv")

df["job_start_ts"] = pd.to_datetime(
    df["job_start_ts"], utc=True
)

df = df.sort_values("job_start_ts").reset_index(drop=True)

# =====================================
# 2. SELECT SAFE FEATURES
# =====================================

leakage_columns = [
    "actual_duration_s",
    "retry_count",
    "partial_bytes_transferred",
    "error_code"
]

drop_columns = leakage_columns + ["failed", "job_id"]

features = [
    col for col in df.columns
    if col not in drop_columns
]

# =====================================
# 3. CREATE REFERENCE AND CURRENT DATA
# =====================================

n = len(df)

reference = df.iloc[:int(n * 0.70)]
current = df.iloc[int(n * 0.85):]

print("Reference records:", len(reference))
print("Current records:", len(current))


# =====================================
# 4. PSI CALCULATION
# =====================================

def calculate_psi(reference_values, current_values):

    eps = 0.0001

    ref = pd.Series(reference_values).dropna()
    cur = pd.Series(current_values).dropna()

    if len(ref) == 0 or len(cur) == 0:
        return np.nan

    if pd.api.types.is_numeric_dtype(ref):

        # Create bins using reference data
        bins = np.unique(
            np.quantile(ref, np.linspace(0, 1, 11))
        )

        if len(bins) < 2:
            return 0.0

        bins[0] = -np.inf
        bins[-1] = np.inf

        ref_counts = pd.cut(
            ref, bins=bins, include_lowest=True
        ).value_counts(sort=False)

        cur_counts = pd.cut(
            cur, bins=bins, include_lowest=True
        ).value_counts(sort=False)

    else:

        # Group rare/unseen categories into OTHER
        categories = ref.value_counts().head(10).index

        ref_grouped = ref.where(
            ref.isin(categories), "OTHER"
        )

        cur_grouped = cur.where(
            cur.isin(categories), "OTHER"
        )

        all_categories = list(categories) + ["OTHER"]

        ref_counts = (
            ref_grouped.value_counts()
            .reindex(all_categories, fill_value=0)
        )

        cur_counts = (
            cur_grouped.value_counts()
            .reindex(all_categories, fill_value=0)
        )

    ref_pct = ref_counts / ref_counts.sum()
    cur_pct = cur_counts / cur_counts.sum()

    ref_pct = ref_pct.clip(lower=eps)
    cur_pct = cur_pct.clip(lower=eps)

    psi = np.sum(
        (cur_pct - ref_pct) *
        np.log(cur_pct / ref_pct)
    )

    return psi


# =====================================
# 5. CHECK FEATURE DRIFT
# =====================================

results = []

for col in features:

    psi = calculate_psi(
        reference[col],
        current[col]
    )

    if pd.isna(psi):
        status = "INSUFFICIENT DATA"
    elif psi < 0.10:
        status = "LOW DRIFT"
    elif psi < 0.20:
        status = "MODERATE DRIFT"
    else:
        status = "HIGH DRIFT"

    results.append({
        "Feature": col,
        "PSI": psi,
        "Status": status
    })


# =====================================
# 6. DISPLAY RESULTS
# =====================================

results_df = pd.DataFrame(results)

print("\nDRIFT DETECTION RESULTS")

print(
    results_df.to_string(index=False)
)

results_df.to_csv(
    "drift_report.csv",
    index=False
)

print("\nDrift report saved successfully!")
