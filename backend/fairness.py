
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from fairlearn.metrics import MetricFrame

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "raw" / "loan_approval_dataset.csv"
DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True, parents=True)

# Load model and test data
model = joblib.load(MODEL_DIR / "random_forest.joblib")

X_test = pd.read_csv(DATA_DIR / "X_test.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0]

# Recreate the original split to recover group attributes
df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

for column in ["education", "self_employed", "loan_status"]:
    df[column] = df[column].str.strip()

X_raw = df.drop(columns=["loan_id", "loan_status"])
y_raw = df["loan_status"].map({
    "Approved": 1,
    "Rejected": 0
})

_, X_test_raw, _, _ = train_test_split(
    X_raw,
    y_raw,
    test_size=0.20,
    random_state=42,
    stratify=y_raw
)

X_test_raw = X_test_raw.reset_index(drop=True)

# Generate predictions
y_pred = model.predict(X_test)

print("Overall test accuracy:", round(
    accuracy_score(y_test, y_pred), 4
))

# Fairness metric functions
def selection_rate(y_true, y_pred):
    return np.mean(y_pred)

def false_positive_rate(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()
    return fp / (fp + tn) if (fp + tn) else 0

def false_negative_rate(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()
    return fn / (fn + tp) if (fn + tp) else 0

metrics = {
    "accuracy": accuracy_score,
    "selection_rate": selection_rate,
    "false_positive_rate": false_positive_rate,
    "false_negative_rate": false_negative_rate
}

all_results = []

# Evaluate each sensitive feature separately
for attribute in ["education", "self_employed"]:

    print("\n" + "=" * 60)
    print("FAIRNESS ANALYSIS:", attribute.upper())
    print("=" * 60)

    sensitive = X_test_raw[attribute]

    frame = MetricFrame(
        metrics=metrics,
        y_true=y_test,
        y_pred=y_pred,
        sensitive_features=sensitive
    )

    print("\nMetrics by group:")
    print(frame.by_group)

    print("\nDifference between groups:")
    print(frame.difference(method="between_groups"))

    # Save group results
    group_results = frame.by_group.reset_index()
    group_results = group_results.rename(
        columns={attribute: "Group"}
    )
    group_results.insert(0, "Sensitive_Attribute", attribute)

    all_results.append(group_results)

# Save fairness report
final_report = pd.concat(
    all_results,
    ignore_index=True
)

final_report.to_csv(
    REPORT_DIR / "fairness_report.csv",
    index=False
)

print("\nFAIRNESS ANALYSIS COMPLETED")
print("Report saved: reports/fairness_report.csv")
