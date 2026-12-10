
import pandas as pd
import numpy as np
import joblib
import shap

from pathlib import Path
from lime.lime_tabular import LimeTabularExplainer

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load trained Random Forest model
model = joblib.load(
    MODEL_DIR / "random_forest.joblib"
)

# Load processed datasets
X_train = pd.read_csv(DATA_DIR / "X_train.csv")
X_test = pd.read_csv(DATA_DIR / "X_test.csv")
y_test = pd.read_csv(DATA_DIR / "y_test.csv").iloc[:, 0]

feature_names = X_train.columns.tolist()

# ------------------------------------------------
# SHAP EXPLANATION
# ------------------------------------------------

print("\nGenerating SHAP explanations...")

explainer = shap.TreeExplainer(model)

# Explain a sample of test records
X_sample = X_test.iloc[:100]

shap_result = explainer(X_sample)

shap_values = np.asarray(shap_result.values)

# Select Approved class explanations
if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]

# Global feature importance
importance = np.abs(shap_values).mean(axis=0)

shap_importance = pd.DataFrame({
    "Feature": feature_names,
    "Mean_SHAP_Importance": importance
})

shap_importance = shap_importance.sort_values(
    by="Mean_SHAP_Importance",
    ascending=False
)

shap_importance.to_csv(
    REPORT_DIR / "shap_feature_importance.csv",
    index=False
)

print("\nTop SHAP features:")
print(shap_importance.head(10).to_string(index=False))

# Individual SHAP explanation
local_shap = pd.DataFrame({
    "Feature": feature_names,
    "Feature_Value": X_test.iloc[0].values,
    "SHAP_Value": shap_values[0]
})

local_shap["Impact"] = np.where(
    local_shap["SHAP_Value"] > 0,
    "Supports Approval",
    "Supports Rejection"
)

local_shap.to_csv(
    REPORT_DIR / "shap_individual_explanation.csv",
    index=False
)

# ------------------------------------------------
# LIME EXPLANATION
# ------------------------------------------------

print("\nGenerating LIME explanation...")

lime_explainer = LimeTabularExplainer(
    training_data=X_train.values,
    feature_names=feature_names,
    class_names=["Rejected", "Approved"],
    mode="classification",
    discretize_continuous=True,
    random_state=42
)

# Explain the first test record
instance = X_test.iloc[0].values

lime_explanation = lime_explainer.explain_instance(
    data_row=instance,
    predict_fn=model.predict_proba,
    num_features=len(feature_names),
    num_samples=5000
)

lime_results = lime_explanation.as_list(
    label=1
)

lime_df = pd.DataFrame(
    lime_results,
    columns=["Feature_Condition", "LIME_Weight"]
)

lime_df["Impact"] = np.where(
    lime_df["LIME_Weight"] > 0,
    "Supports Approval",
    "Supports Rejection"
)

lime_df.to_csv(
    REPORT_DIR / "lime_individual_explanation.csv",
    index=False
)

# ------------------------------------------------
# PREDICTION SUMMARY
# ------------------------------------------------

prediction = int(model.predict(X_test.iloc[[0]])[0])

probability = model.predict_proba(
    X_test.iloc[[0]]
)[0]

print("\nINDIVIDUAL LOAN EXPLANATION")
print("--------------------------------")

print(
    "Actual status:",
    "Approved" if y_test.iloc[0] == 1 else "Rejected"
)

print(
    "Predicted status:",
    "Approved" if prediction == 1 else "Rejected"
)

print(
    "Approval probability:",
    round(probability[1] * 100, 2), "%"
)

print("\nSHAP and LIME explanations generated.")

print("\nReports saved:")
print("shap_feature_importance.csv")
print("shap_individual_explanation.csv")
print("lime_individual_explanation.csv")
