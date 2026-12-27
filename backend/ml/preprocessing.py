"""Unified preprocessing and domain feature engineering pipeline for LoanWise AI 2.0.

The exact same LoanFeatureEngineer + ColumnTransformer pipeline is used during:
- Model training
- Validation and test evaluation
- FastAPI /predict and /explain inference
- SHAP and LIME explanations
"""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RAW_CATEGORICAL_COLUMNS: List[str] = ["education", "self_employed"]

RAW_NUMERIC_COLUMNS: List[str] = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "bank_asset_value",
]

RAW_FEATURE_COLUMNS: List[str] = RAW_CATEGORICAL_COLUMNS + RAW_NUMERIC_COLUMNS

ENGINEERED_NUMERIC_COLUMNS: List[str] = [
    "total_assets",
    "loan_to_income",
    "loan_to_asset_ratio",
    "income_per_person",
    "estimated_annual_emi",
    "emi_to_income",
    "liquid_assets_to_loan",
]

ALL_NUMERIC_COLUMNS: List[str] = RAW_NUMERIC_COLUMNS + ENGINEERED_NUMERIC_COLUMNS

LEGACY_V2_RAW_NUMERIC_COLUMNS: List[str] = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]

LEGACY_V2_NUMERIC_COLUMNS: List[str] = LEGACY_V2_RAW_NUMERIC_COLUMNS + [
    "total_assets",
    "loan_to_income",
    "estimated_annual_emi",
    "emi_to_income",
    "assets_to_loan",
    "liquid_assets_to_loan",
    "income_per_dependent",
]

ASSET_COLUMNS: List[str] = [
    "residential_assets_value",
    "commercial_assets_value",
    "bank_asset_value",
]


class LoanFeatureEngineer(BaseEstimator, TransformerMixin):
    """Sanitize raw loan application inputs and engineer deterministic financial ratios."""

    def __init__(self, assumed_annual_rate: float = 0.095, schema_mode: str = "v3") -> None:
        self.assumed_annual_rate = assumed_annual_rate
        self.schema_mode = schema_mode

    def fit(self, X: pd.DataFrame, y: Any = None) -> "LoanFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            expected_cols = (
                RAW_CATEGORICAL_COLUMNS + LEGACY_V2_RAW_NUMERIC_COLUMNS
                if getattr(self, "schema_mode", "v3") == "v2"
                else RAW_FEATURE_COLUMNS
            )
            df = pd.DataFrame(X, columns=expected_cols)
        else:
            df = X.copy()

        df.columns = [str(col).strip() for col in df.columns]

        use_v2_schema = (
            getattr(self, "schema_mode", None) == "v2"
            or "luxury_assets_value" in df.columns
        )

        if use_v2_schema:
            return self._transform_v2_legacy(df)

        for col in RAW_FEATURE_COLUMNS:
            if col not in df.columns:
                raise ValueError(f"Missing required feature column: {col}")

        df = df[RAW_FEATURE_COLUMNS].copy()

        # Normalize categorical strings cleanly
        df["education"] = (
            df["education"]
            .fillna("Graduate")
            .astype(str)
            .str.strip()
        )
        df["self_employed"] = (
            df["self_employed"]
            .fillna("No")
            .astype(str)
            .str.strip()
        )

        # Ensure numeric types and clip invalid negative asset values found in raw data
        for col in RAW_NUMERIC_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        for asset_col in ASSET_COLUMNS:
            df[asset_col] = df[asset_col].clip(lower=0.0)

        df["no_of_dependents"] = df["no_of_dependents"].clip(lower=0.0, upper=20.0)
        df["loan_term"] = df["loan_term"].clip(lower=1.0, upper=40.0)
        df["cibil_score"] = df["cibil_score"].clip(lower=300.0, upper=900.0)
        df["income_annum"] = df["income_annum"].clip(lower=1.0)
        df["loan_amount"] = df["loan_amount"].clip(lower=1.0)

        # Engineered affordability & collateral ratios (excluding luxury assets)
        total_assets = (
            df["residential_assets_value"].fillna(0.0)
            + df["commercial_assets_value"].fillna(0.0)
            + df["bank_asset_value"].fillna(0.0)
        )

        monthly_rate = self.assumed_annual_rate / 12.0
        n_months = df["loan_term"].fillna(10.0) * 12.0
        factor = np.power(1.0 + monthly_rate, n_months)
        monthly_emi = (
            df["loan_amount"]
            * monthly_rate
            * factor
            / np.maximum(factor - 1.0, 1e-6)
        )
        estimated_annual_emi = monthly_emi * 12.0

        safe_income = np.maximum(df["income_annum"], 1.0)
        safe_loan = np.maximum(df["loan_amount"], 1.0)

        # Safe Loan-to-Asset ratio: cap at 100.0 when total_assets == 0 to avoid ZeroDivisionError
        loan_to_asset_ratio = np.where(
            total_assets > 0.0,
            np.minimum(safe_loan / np.maximum(total_assets, 1.0), 100.0),
            100.0,
        )

        df["total_assets"] = total_assets
        df["loan_to_income"] = safe_loan / safe_income
        df["loan_to_asset_ratio"] = loan_to_asset_ratio
        df["income_per_person"] = safe_income / (
            1.0 + df["no_of_dependents"].fillna(0.0)
        )
        df["estimated_annual_emi"] = estimated_annual_emi
        df["emi_to_income"] = estimated_annual_emi / safe_income
        df["liquid_assets_to_loan"] = (
            df["bank_asset_value"].fillna(0.0) / safe_loan
        )

        return df[RAW_CATEGORICAL_COLUMNS + ALL_NUMERIC_COLUMNS]

    def _transform_v2_legacy(self, df: pd.DataFrame) -> pd.DataFrame:
        """Backward-compatible transform preserving models/v2_0_0 rollback support."""
        for col in RAW_FEATURE_COLUMNS:
            if col not in df.columns:
                raise ValueError(f"Missing required feature column: {col}")

        if "luxury_assets_value" not in df.columns:
            df["luxury_assets_value"] = 0.0

        req_cols = RAW_CATEGORICAL_COLUMNS + LEGACY_V2_RAW_NUMERIC_COLUMNS
        df = df[req_cols].copy()

        df["education"] = (
            df["education"].fillna("Graduate").astype(str).str.strip()
        )
        df["self_employed"] = (
            df["self_employed"].fillna("No").astype(str).str.strip()
        )

        for col in LEGACY_V2_RAW_NUMERIC_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        for asset_col in ASSET_COLUMNS + ["luxury_assets_value"]:
            df[asset_col] = df[asset_col].clip(lower=0.0)

        df["no_of_dependents"] = df["no_of_dependents"].clip(lower=0.0, upper=20.0)
        df["loan_term"] = df["loan_term"].clip(lower=1.0, upper=40.0)
        df["cibil_score"] = df["cibil_score"].clip(lower=300.0, upper=900.0)
        df["income_annum"] = df["income_annum"].clip(lower=1.0)
        df["loan_amount"] = df["loan_amount"].clip(lower=1.0)

        total_assets = (
            df["residential_assets_value"].fillna(0.0)
            + df["commercial_assets_value"].fillna(0.0)
            + df["luxury_assets_value"].fillna(0.0)
            + df["bank_asset_value"].fillna(0.0)
        )
        monthly_rate = self.assumed_annual_rate / 12.0
        n_months = df["loan_term"].fillna(10.0) * 12.0
        factor = np.power(1.0 + monthly_rate, n_months)
        monthly_emi = (
            df["loan_amount"]
            * monthly_rate
            * factor
            / np.maximum(factor - 1.0, 1e-6)
        )
        estimated_annual_emi = monthly_emi * 12.0

        safe_income = np.maximum(df["income_annum"], 1.0)
        safe_loan = np.maximum(df["loan_amount"], 1.0)

        df["total_assets"] = total_assets
        df["loan_to_income"] = safe_loan / safe_income
        df["estimated_annual_emi"] = estimated_annual_emi
        df["emi_to_income"] = estimated_annual_emi / safe_income
        df["assets_to_loan"] = total_assets / safe_loan
        df["liquid_assets_to_loan"] = (
            df["bank_asset_value"].fillna(0.0) / safe_loan
        )
        df["income_per_dependent"] = safe_income / (
            1.0 + df["no_of_dependents"].fillna(0.0)
        )

        return df[RAW_CATEGORICAL_COLUMNS + LEGACY_V2_NUMERIC_COLUMNS]


def build_preprocessor() -> Pipeline:
    """Create the single reusable preprocessing Pipeline for training & serving."""
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=[["Graduate", "Not Graduate"], ["No", "Yes"]],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, RAW_CATEGORICAL_COLUMNS),
            ("numeric", numeric_pipeline, ALL_NUMERIC_COLUMNS),
        ],
        remainder="drop",
    )

    return Pipeline(
        steps=[
            ("feature_engineer", LoanFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )


def get_processed_feature_names(preprocessor: Pipeline) -> List[str]:
    """Return human-consistent processed feature names from a fitted preprocessor."""
    ct = preprocessor.named_steps["column_transformer"]
    return [str(name) for name in ct.get_feature_names_out()]


def transform_to_dataframe(
    preprocessor: Pipeline,
    raw_df: pd.DataFrame,
) -> pd.DataFrame:
    """Transform raw application DataFrame into a column-labeled DataFrame."""
    transformed = preprocessor.transform(raw_df)
    feature_names = get_processed_feature_names(preprocessor)
    return pd.DataFrame(transformed, columns=feature_names)


def evaluate_prediction_reliability(
    raw_data: Dict[str, Any],
    approval_prob: float,
    reference_stats: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Assess model confidence, out-of-distribution signals, and manual-review flags."""
    reasons: List[str] = []

    income = float(raw_data.get("income_annum", 0) or 0)
    loan_amount = float(raw_data.get("loan_amount", 0) or 0)
    loan_term = float(raw_data.get("loan_term", 1) or 1)
    cibil = float(raw_data.get("cibil_score", 300) or 300)
    total_assets = sum(float(raw_data.get(col, 0) or 0) for col in ASSET_COLUMNS)

    loan_to_income = loan_amount / max(income, 1.0)
    loan_to_assets = (loan_amount / total_assets) if total_assets > 0 else None
    monthly_rate = 0.095 / 12.0
    n_months = max(loan_term, 1.0) * 12.0
    factor = (1.0 + monthly_rate) ** n_months
    annual_emi = (
        loan_amount * monthly_rate * factor / max(factor - 1.0, 1e-6)
    ) * 12.0
    emi_to_income = annual_emi / max(income, 1.0)

    # Confidence / boundary uncertainty band
    if 0.40 <= approval_prob <= 0.60:
        reasons.append(
            f"Predicted approval probability ({approval_prob * 100:.1f}%) is near the decision threshold."
        )

    # Affordability / OOD flags
    if loan_to_income > 8.0:
        reasons.append(
            f"Requested loan-to-income ratio ({loan_to_income:.1f}x) is unusually high relative to typical training profiles."
        )
    if emi_to_income > 0.70:
        reasons.append(
            f"Estimated annual EMI consumes {emi_to_income * 100:.0f}% of reported annual income."
        )
    if total_assets == 0 and loan_amount > income:
        reasons.append(
            "Zero declared collateral/bank assets with loan exceeding annual income (outside typical training profile)."
        )
    # Separate training distribution checks: strict min/max vs inner p05/p95 core coverage
    outside_minmax_fields: List[str] = []
    outside_core_fields: List[str] = []
    if reference_stats:
        for feat_key, feat_label in [
            ("no_of_dependents", "Number of dependents"),
            ("income_annum", "Reported annual income"),
            ("loan_amount", "Requested loan amount"),
            ("loan_term", "Loan term"),
            ("cibil_score", "CIBIL score"),
            ("residential_assets_value", "Residential assets value"),
            ("commercial_assets_value", "Commercial assets value"),
            ("bank_asset_value", "Bank asset value"),
        ]:
            stat = reference_stats.get(feat_key)
            if not stat:
                continue
            f_min = stat.get("min")
            f_max = stat.get("max")
            f_p05 = stat.get("p05")
            f_p95 = stat.get("p95")
            val = float(raw_data.get(feat_key, 0) or 0)
            if f_min is not None and f_max is not None and (val < f_min or val > f_max):
                outside_minmax_fields.append(feat_label)
                reasons.append(
                    f"{feat_label} falls outside the historical training distribution range."
                )
            elif f_p05 is not None and f_p95 is not None and (val < f_p05 or val > f_p95):
                outside_core_fields.append(feat_label)

    if cibil < 550 and approval_prob >= 0.50:
        reasons.append(
            f"Low CIBIL score ({int(cibil)}) received a borderline/positive score; manual underwriter review recommended."
        )

    # Severe boundary uncertainty or critical OOD conflict triggers Manual Review
    boundary_uncertain = 0.40 <= approval_prob <= 0.60
    critical_conflict = (cibil < 500 and approval_prob >= 0.50) or emi_to_income > 0.85
    requires_manual_review = boundary_uncertain or critical_conflict
    threshold_distance = round(abs(approval_prob - 0.50), 4)

    if requires_manual_review:
        confidence_level = "Low (Manual Review)"
    elif approval_prob >= 0.80 or approval_prob <= 0.20:
        confidence_level = "High"
    else:
        confidence_level = "Moderate"

    if requires_manual_review:
        decision_status = "Manual Review"
        assessment_outcome = "Manual Review Recommended"
    elif approval_prob >= 0.50:
        decision_status = "Approved"
        assessment_outcome = "Predicted Approval"
    else:
        decision_status = "Rejected"
        assessment_outcome = "Predicted Rejection"

    # Separate data-support reliability indicator derived from training coverage & ratio norms
    unusual_combination = (
        (total_assets == 0 and loan_amount > income)
        or loan_to_income > 8.0
        or emi_to_income > 0.70
    )
    if outside_minmax_fields or (total_assets == 0 and loan_amount > income) or loan_to_income > 10.0:
        reliability_indicator = "Outside Validated Range"
        reliability_summary = (
            "One or more applicant inputs or financial ratios fall outside the model's "
            "observed training bounds; treat the estimate with caution and verify manually."
        )
    elif len(outside_core_fields) >= 2 or boundary_uncertain or unusual_combination:
        reliability_indicator = "Limited Data Support"
        reliability_summary = (
            "Profile sits near the decision boundary or in sparser tail percentiles of the "
            "training distribution, reducing training data density around this case."
        )
    else:
        reliability_indicator = "High Data Support"
        reliability_summary = (
            "All inputs lie within well-represented training distribution ranges and away from "
            "the borderline decision region."
        )

    return {
        "decision_status": decision_status,
        "assessment_outcome": assessment_outcome,
        "requires_manual_review": requires_manual_review,
        "confidence_level": confidence_level,
        "reliability_indicator": reliability_indicator,
        "reliability_summary": reliability_summary,
        "threshold_distance": threshold_distance,
        "review_reasons": reasons,
        "affordability_metrics": {
            "loan_to_income": round(loan_to_income, 2),
            "emi_to_income": round(emi_to_income, 4),
            "total_assets": round(total_assets, 2),
            "loan_to_assets": round(loan_to_assets, 2)
            if loan_to_assets is not None
            else None,
            "estimated_annual_emi": round(annual_emi, 2),
        },
        "disclaimer": (
            "Decision support only — predictions and probabilities reflect historical "
            "model patterns and do not constitute an official bank lending decision."
        ),
    }
