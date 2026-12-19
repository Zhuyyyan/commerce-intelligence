# ============================================================
# 03_feature_engineering.py
# Project: Online Shoppers Purchasing Intention Prediction
# Purpose: Feature Engineering + Group-aware Data Splitting
# Random State: 2026
# ============================================================

from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


# 1. PROJECT PATHS
ROOT = Path(__file__).resolve().parent

RAW_PATH = ROOT / "data" / "raw" / "online_shoppers_intention.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 2026
N_SPLITS = 5
TARGET = "Revenue"


# 2. DEFINE ORIGINAL FEATURES

NUMERIC_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay"
]

CATEGORICAL_FEATURES = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend"
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

PAGE_COUNT_COLUMNS = [
    "Administrative",
    "Informational",
    "ProductRelated"
]

DURATION_COLUMNS = [
    "Administrative_Duration",
    "Informational_Duration",
    "ProductRelated_Duration"
]


# 3. LOAD DATA

print("\n========== 1. LOAD DATA ==========")

if not RAW_PATH.exists():
    raise FileNotFoundError(
        f"Cannot find dataset: {RAW_PATH}"
    )

df = pd.read_csv(RAW_PATH, encoding="utf-8-sig")

print("Original shape:", df.shape)


# 4. DATA VALIDATION

print("\n========== 2. DATA VALIDATION ==========")

required_columns = FEATURE_COLUMNS + [TARGET]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

df = df[required_columns].copy()

# Convert numerical features
for col in NUMERIC_FEATURES:
    df[col] = pd.to_numeric(df[col], errors="raise")

# Convert target into 0 and 1
if pd.api.types.is_bool_dtype(df[TARGET]):
    df[TARGET] = df[TARGET].astype(int)

else:
    target_mapping = {
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0
    }

    df[TARGET] = (
        df[TARGET]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(target_mapping)
    )

    if df[TARGET].isna().any():
        raise ValueError("Invalid values found in Revenue.")

    df[TARGET] = df[TARGET].astype(int)

if set(df[TARGET].unique()) != {0, 1}:
    raise ValueError("Target must contain both classes: 0 and 1.")

print("Missing values:", df.isnull().sum().sum())
print("Target distribution:")
print(df[TARGET].value_counts())


# 5. CREATE ENGINEERED FEATURES

print("\n========== 3. FEATURE ENGINEERING ==========")

df_engineered = df.copy()


# Feature 1: Product-related page share
# Measures the proportion of product pages
# among all pages viewed.

total_pages = df_engineered[
    PAGE_COUNT_COLUMNS
].sum(axis=1, min_count=len(PAGE_COUNT_COLUMNS))


# Feature 2: Product-related duration share
# Measures the proportion of browsing time
# spent on product-related pages.

total_duration = df_engineered[
    DURATION_COLUMNS
].sum(axis=1, min_count=len(DURATION_COLUMNS))


def safe_ratio(numerator, denominator):

    result = numerator / denominator.mask(
        denominator.eq(0)
    )

    result = result.mask(
        denominator.eq(0), 0.0
    )

    return result


df_engineered["ProductRelatedPageShare"] = safe_ratio(
    df_engineered["ProductRelated"],
    total_pages
)

df_engineered["ProductRelatedDurationShare"] = safe_ratio(
    df_engineered["ProductRelated_Duration"],
    total_duration
)


# Feature 3: Average duration per product page
# Measures average time spent on each product page.

df_engineered["AverageProductPageDuration"] = safe_ratio(
    df_engineered["ProductRelated_Duration"],
    df_engineered["ProductRelated"]
)

ENGINEERED_FEATURES = [
    "ProductRelatedPageShare",
    "ProductRelatedDurationShare",
    "AverageProductPageDuration"
]

print("New features created:")
for feature in ENGINEERED_FEATURES:
    print(" -", feature)

print("Original feature count:", len(FEATURE_COLUMNS))
print(
    "Engineered feature count:",
    len(FEATURE_COLUMNS) + len(ENGINEERED_FEATURES)
)


# 6. IDENTIFY DUPLICATE FEATURE GROUPS

print("\n========== 4. DUPLICATE GROUP CHECK ==========")

# Exclude PageValues when constructing groups.
# This ensures that identical inputs in the
# PageValues ablation experiment stay together.

GROUP_FEATURES = [
    col for col in FEATURE_COLUMNS
    if col != "PageValues"
]

groups = df.groupby(
    GROUP_FEATURES,
    dropna=False,
    sort=False
).ngroup()

duplicate_rows = int(
    df.duplicated(
        subset=GROUP_FEATURES,
        keep=False
    ).sum()
)

group_check = pd.DataFrame({
    "group_id": groups.to_numpy(),
    TARGET: df[TARGET].to_numpy()
})

conflicting_groups = int(
    (
        group_check.groupby("group_id")[TARGET]
        .nunique() > 1
    ).sum()
)

print("Unique feature groups:", groups.nunique())
print("Rows in duplicated feature groups:", duplicate_rows)
print("Groups with conflicting targets:", conflicting_groups)

if conflicting_groups > 0:
    print(
        "WARNING: Some identical feature groups "
        "have different target labels."
    )


# 7. STRATIFIED GROUP DATA SPLITTING

print("\n========== 5. DATA SPLITTING ==========")

splitter = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

train_positions, test_positions = next(
    splitter.split(
        df[FEATURE_COLUMNS],
        df[TARGET],
        groups
    )
)

train_indices = df.index[train_positions]
test_indices = df.index[test_positions]


# 8. PREPARE TWO FEATURE SETS

df_base = df[
    FEATURE_COLUMNS + [TARGET]
].copy()

df_enhanced = df_base.copy()

for feature in ENGINEERED_FEATURES:
    df_enhanced[feature] = df_engineered[feature]


def export_split(data, indices):

    part = data.loc[indices].copy()

    # Metadata only. Never use group_id as a predictor.
    part.insert(
        0,
        "group_id",
        groups.loc[indices].to_numpy()
    )

    return part.reset_index(drop=True)


train_base = export_split(df_base, train_indices)
test_base = export_split(df_base, test_indices)

train_enhanced = export_split(df_enhanced, train_indices)
test_enhanced = export_split(df_enhanced, test_indices)


# 9. SAVE PROCESSED DATASETS

print("\n========== 6. SAVE DATASETS ==========")

train_base.to_csv(
    PROCESSED_DIR / "train_base.csv",
    index=False,
    encoding="utf-8-sig"
)

test_base.to_csv(
    PROCESSED_DIR / "test_base.csv",
    index=False,
    encoding="utf-8-sig"
)

train_enhanced.to_csv(
    PROCESSED_DIR / "train_engineered.csv",
    index=False,
    encoding="utf-8-sig"
)

test_enhanced.to_csv(
    PROCESSED_DIR / "test_engineered.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Four datasets saved successfully.")


# 10. SAVE SPLIT SUMMARY

def get_split_summary(name, data):

    return {
        "Dataset": name,
        "Samples": len(data),
        "Negative": int((data[TARGET] == 0).sum()),
        "Positive": int((data[TARGET] == 1).sum()),
        "Positive_Rate_Pct": round(
            data[TARGET].mean() * 100, 2
        ),
        "Unique_Groups": data["group_id"].nunique()
    }


summary = pd.DataFrame([
    get_split_summary("Train", train_base),
    get_split_summary("Test", test_base)
])

summary.to_csv(
    RESULTS_DIR / "03_split_summary.csv",
    index=False,
    encoding="utf-8-sig"
)


# 11. SAVE FEATURE DICTIONARY

feature_dictionary = pd.DataFrame([
    {
        "Feature": "ProductRelatedPageShare",
        "Description": "Product-related pages / Total pages viewed"
    },
    {
        "Feature": "ProductRelatedDurationShare",
        "Description": "Product-related duration / Total browsing duration"
    },
    {
        "Feature": "AverageProductPageDuration",
        "Description": "Product-related duration / Product-related page count"
    }
])

feature_dictionary.to_csv(
    RESULTS_DIR / "03_feature_dictionary.csv",
    index=False,
    encoding="utf-8-sig"
)


# 12. FINAL REPORT

print("\n========== 7. SPLIT SUMMARY ==========")
print(summary.to_string(index=False))

print("\n========== FEATURE ENGINEERING COMPLETED ==========")

print("Base training shape:", train_base.shape)
print("Base testing shape:", test_base.shape)

print("Engineered training shape:", train_enhanced.shape)
print("Engineered testing shape:", test_enhanced.shape)

print("\nFiles saved in:")
print(PROCESSED_DIR)
print(RESULTS_DIR)

print("\nIMPORTANT:")
print("1. Original raw data was not modified.")
print("2. group_id is metadata, NOT a model feature.")
print("3. Preprocessing must be fitted on training folds only.")
print("4. The same train/test split is used for both feature sets.")

print("\n========== PROCESS COMPLETED ==========")
