
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "raw" / "loan_approval_dataset.csv"
PROCESSED_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

# Clean categorical values
categorical_columns = ["education", "self_employed", "loan_status"]

for column in categorical_columns:
    df[column] = df[column].str.strip()

# Remove duplicate records if any
df = df.drop_duplicates()

# Separate features and target
X = df.drop(columns=["loan_id", "loan_status"])

y = df["loan_status"].map({
    "Approved": 1,
    "Rejected": 0
})

if y.isna().any():
    raise ValueError("Unexpected loan_status values found.")

# Identify columns
categorical_features = ["education", "self_employed"]

numeric_features = [
    column for column in X.columns
    if column not in categorical_features
]

# Split before fitting preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Build preprocessing transformer
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features
        ),
        (
            "numeric",
            "passthrough",
            numeric_features
        )
    ]
)

# Fit only on training data
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Get processed feature names
feature_names = preprocessor.get_feature_names_out()

# Convert to DataFrames
X_train_df = pd.DataFrame(
    X_train_processed,
    columns=feature_names
)

X_test_df = pd.DataFrame(
    X_test_processed,
    columns=feature_names
)

# Save processed datasets
X_train_df.to_csv(
    PROCESSED_DIR / "X_train.csv", index=False
)

X_test_df.to_csv(
    PROCESSED_DIR / "X_test.csv", index=False
)

y_train.to_csv(
    PROCESSED_DIR / "y_train.csv",
    index=False,
    header=["loan_status"]
)

y_test.to_csv(
    PROCESSED_DIR / "y_test.csv",
    index=False,
    header=["loan_status"]
)

# Save fitted preprocessor
joblib.dump(
    preprocessor,
    MODEL_DIR / "preprocessor.joblib"
)

# Save feature names
(PROCESSED_DIR / "feature_names.txt").write_text(
    "\n".join(feature_names),
    encoding="utf-8"
)

print("\nPREPROCESSING COMPLETED SUCCESSFULLY")

print("\nOriginal dataset:", df.shape)
print("Training features:", X_train_df.shape)
print("Testing features:", X_test_df.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nProcessed features:")
print(list(feature_names))

print("\nSaved preprocessing files successfully.")
