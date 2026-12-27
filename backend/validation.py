"""Centralized loan input validation, Indian currency formatting, and financial consistency checks."""

import json
import math
from pathlib import Path
from typing import Any, Dict, List

from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, field_validator
from pydantic_core import PydanticCustomError

BASE_DIR = Path(__file__).resolve().parent.parent
SHARED_CONFIG_PATH = BASE_DIR / "shared" / "loan_validation_config.json"
FRONTEND_CONFIG_PATH = (
    BASE_DIR / "frontend" / "src" / "config" / "loanValidationConfig.json"
)


def _load_validation_config() -> Dict[str, Any]:
    """Load the single authoritative validation configuration JSON."""
    config_path = (
        SHARED_CONFIG_PATH if SHARED_CONFIG_PATH.exists() else FRONTEND_CONFIG_PATH
    )
    if not config_path.exists():
        raise FileNotFoundError(
            "Centralized loan validation configuration file was not found."
        )
    return json.loads(config_path.read_text(encoding="utf-8"))


VALIDATION_CONFIG: Dict[str, Any] = _load_validation_config()
FIELD_RULES: Dict[str, Dict[str, Any]] = VALIDATION_CONFIG["fields"]
CONSISTENCY_THRESHOLDS: Dict[str, Any] = VALIDATION_CONFIG["consistency_thresholds"]

ASSET_FIELD_NAMES: List[str] = [
    "residential_assets_value",
    "commercial_assets_value",
    "bank_asset_value",
]


def format_indian_number(value: int | float) -> str:
    """Format an integer in the Indian numbering system without float precision loss."""
    int_val = int(value)
    sign = "-" if int_val < 0 else ""
    digits = str(abs(int_val))
    if len(digits) <= 3:
        return f"{sign}{digits}"
    last_three = digits[-3:]
    rest = digits[:-3]
    groups: List[str] = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    groups.reverse()
    return f"{sign}{','.join(groups)},{last_three}"


def format_indian_currency(value: int | float) -> str:
    """Format an integer as Indian Rupees (e.g. 100000 -> ₹1,00,000)."""
    return f"₹{format_indian_number(value)}"


def format_field_message(field_name: str, key: str) -> str:
    """Render a configured field message dynamically with min/max placeholders."""
    rule = FIELD_RULES[field_name]
    template = rule["messages"][key]
    if rule["type"] != "integer":
        return template

    min_val = rule["min"]
    max_val = rule["max"]
    min_formatted = (
        format_indian_currency(min_val)
        if rule.get("is_currency")
        else format_indian_number(min_val)
    )
    max_formatted = (
        format_indian_currency(max_val)
        if rule.get("is_currency")
        else format_indian_number(max_val)
    )
    return template.format(
        min=min_val,
        max=max_val,
        min_formatted=min_formatted,
        max_formatted=max_formatted,
    )


def get_field_limits(field_name: str) -> Dict[str, Any] | None:
    """Return applicable validation limits metadata for a field."""
    rule = FIELD_RULES.get(field_name)
    if not rule:
        return None
    if rule["type"] == "integer":
        return {
            "type": "integer",
            "min": rule["min"],
            "max": rule["max"],
        }
    return {
        "type": "categorical",
        "accepted_values": list(rule["accepted_values"]),
    }


def _raise_field_error(field_name: str, error_code: str, message: str) -> None:
    """Raise a PydanticCustomError preserving error_code and field name."""
    raise PydanticCustomError(
        error_code,
        "{message}",
        {"message": message, "field_name": field_name},
    )


def validate_categorical_input(field_name: str, value: Any) -> str:
    """Strictly validate a categorical loan field without coercing invalid values."""
    rule = FIELD_RULES[field_name]
    if value is None:
        _raise_field_error(
            field_name,
            "REQUIRED_FIELD",
            format_field_message(field_name, "required"),
        )
    if isinstance(value, bool) or not isinstance(value, str):
        _raise_field_error(
            field_name,
            "INVALID_TYPE",
            format_field_message(field_name, "invalid_choice"),
        )
    if value.strip() == "":
        _raise_field_error(
            field_name,
            "REQUIRED_FIELD",
            format_field_message(field_name, "required"),
        )
    if value not in rule["accepted_values"]:
        _raise_field_error(
            field_name,
            "INVALID_CHOICE",
            format_field_message(field_name, "invalid_choice"),
        )
    return value


def validate_integer_input(field_name: str, value: Any) -> int:
    """Strictly validate an integer loan field without silent clamping or coercion."""
    rule = FIELD_RULES[field_name]

    if value is None:
        _raise_field_error(
            field_name,
            "REQUIRED_FIELD",
            format_field_message(field_name, "required"),
        )

    # In Python bool is a subclass of int, so check bool explicitly first.
    if isinstance(value, bool):
        _raise_field_error(
            field_name,
            "INVALID_TYPE",
            format_field_message(field_name, "type"),
        )

    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            _raise_field_error(
                field_name,
                "NON_FINITE_VALUE",
                format_field_message(field_name, "type"),
            )
        _raise_field_error(
            field_name,
            "DECIMAL_NOT_ALLOWED",
            format_field_message(field_name, "integer"),
        )

    if isinstance(value, str):
        stripped = value.strip()
        if stripped == "":
            _raise_field_error(
                field_name,
                "REQUIRED_FIELD",
                format_field_message(field_name, "required"),
            )
        lower = stripped.lower()
        if lower in {"nan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
            _raise_field_error(
                field_name,
                "NON_FINITE_VALUE",
                format_field_message(field_name, "type"),
            )
        if "." in stripped or "e" in lower:
            _raise_field_error(
                field_name,
                "DECIMAL_OR_SCIENTIFIC_NOT_ALLOWED",
                format_field_message(field_name, "integer"),
            )
        _raise_field_error(
            field_name,
            "INVALID_TYPE",
            format_field_message(field_name, "type"),
        )

    if not isinstance(value, int):
        _raise_field_error(
            field_name,
            "INVALID_TYPE",
            format_field_message(field_name, "type"),
        )

    min_val = rule["min"]
    max_val = rule["max"]

    if value < 0:
        _raise_field_error(
            field_name,
            "NEGATIVE_VALUE",
            format_field_message(field_name, "range"),
        )
    if value < min_val:
        _raise_field_error(
            field_name,
            "BELOW_MINIMUM",
            format_field_message(field_name, "range"),
        )
    if value > max_val:
        _raise_field_error(
            field_name,
            "ABOVE_MAXIMUM",
            format_field_message(field_name, "range"),
        )

    return value


class LoanApplication(BaseModel):
    """Strict Pydantic request schema for loan prediction and explanation endpoints."""

    model_config = ConfigDict(extra="forbid", strict=True)

    no_of_dependents: int
    education: str
    self_employed: str
    income_annum: int
    loan_amount: int
    loan_term: int
    cibil_score: int
    residential_assets_value: int
    commercial_assets_value: int
    bank_asset_value: int

    @field_validator("education", mode="before")
    @classmethod
    def _check_education(cls, value: Any) -> str:
        return validate_categorical_input("education", value)

    @field_validator("self_employed", mode="before")
    @classmethod
    def _check_self_employed(cls, value: Any) -> str:
        return validate_categorical_input("self_employed", value)

    @field_validator("no_of_dependents", mode="before")
    @classmethod
    def _check_dependents(cls, value: Any) -> int:
        return validate_integer_input("no_of_dependents", value)

    @field_validator("income_annum", mode="before")
    @classmethod
    def _check_income(cls, value: Any) -> int:
        return validate_integer_input("income_annum", value)

    @field_validator("loan_amount", mode="before")
    @classmethod
    def _check_loan_amount(cls, value: Any) -> int:
        return validate_integer_input("loan_amount", value)

    @field_validator("loan_term", mode="before")
    @classmethod
    def _check_loan_term(cls, value: Any) -> int:
        return validate_integer_input("loan_term", value)

    @field_validator("cibil_score", mode="before")
    @classmethod
    def _check_cibil_score(cls, value: Any) -> int:
        return validate_integer_input("cibil_score", value)

    @field_validator("residential_assets_value", mode="before")
    @classmethod
    def _check_residential_assets(cls, value: Any) -> int:
        return validate_integer_input("residential_assets_value", value)

    @field_validator("commercial_assets_value", mode="before")
    @classmethod
    def _check_commercial_assets(cls, value: Any) -> int:
        return validate_integer_input("commercial_assets_value", value)

    @field_validator("bank_asset_value", mode="before")
    @classmethod
    def _check_bank_asset(cls, value: Any) -> int:
        return validate_integer_input("bank_asset_value", value)


def format_validation_errors(exc: RequestValidationError) -> Dict[str, Any]:
    """Convert FastAPI RequestValidationError into a standardized 422 response payload."""
    formatted_errors: List[Dict[str, Any]] = []

    for err in exc.errors():
        loc = [part for part in err.get("loc", ()) if part != "body"]
        field_name = str(loc[-1]) if loc else "request"
        err_type = str(err.get("type", "validation_error"))
        raw_msg = str(err.get("msg", "Invalid input value."))

        if err_type == "json_invalid":
            formatted_errors.append(
                {
                    "error_code": "MALFORMED_JSON",
                    "field": "request",
                    "message": "Malformed JSON payload. Please check your request format and numeric values.",
                    "limits": None,
                }
            )
            continue

        if err_type == "extra_forbidden":
            formatted_errors.append(
                {
                    "error_code": "UNEXPECTED_FIELD",
                    "field": field_name,
                    "message": f"Unexpected field '{field_name}' is not allowed.",
                    "limits": None,
                }
            )
            continue

        if err_type == "missing":
            msg = (
                format_field_message(field_name, "required")
                if field_name in FIELD_RULES
                else f"{field_name} is required."
            )
            formatted_errors.append(
                {
                    "error_code": "REQUIRED_FIELD",
                    "field": field_name,
                    "message": msg,
                    "limits": get_field_limits(field_name),
                }
            )
            continue

        # Preserve custom error codes raised by validate_* helpers
        if err_type in {
            "REQUIRED_FIELD",
            "INVALID_TYPE",
            "INVALID_CHOICE",
            "NON_FINITE_VALUE",
            "DECIMAL_NOT_ALLOWED",
            "DECIMAL_OR_SCIENTIFIC_NOT_ALLOWED",
            "NEGATIVE_VALUE",
            "BELOW_MINIMUM",
            "ABOVE_MAXIMUM",
        }:
            formatted_errors.append(
                {
                    "error_code": err_type,
                    "field": field_name,
                    "message": raw_msg,
                    "limits": get_field_limits(field_name),
                }
            )
            continue

        # Fallback for other routes (e.g., auth schemas)
        clean_msg = raw_msg.removeprefix("Value error, ").strip()
        formatted_errors.append(
            {
                "error_code": err_type.upper(),
                "field": field_name,
                "message": clean_msg,
                "limits": get_field_limits(field_name),
            }
        )

    summary_message = (
        formatted_errors[0]["message"]
        if len(formatted_errors) == 1
        else "Please correct the highlighted validation errors and try again."
    )

    return {
        "error_code": "VALIDATION_ERROR",
        "message": summary_message,
        "detail": summary_message,
        "errors": formatted_errors,
    }


def analyze_financial_consistency(
    raw_data: Dict[str, Any],
    reference_stats: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Perform non-blocking financial consistency and out-of-distribution checks."""
    income = float(raw_data.get("income_annum", 0) or 0)
    loan_amount = float(raw_data.get("loan_amount", 0) or 0)
    loan_term = float(raw_data.get("loan_term", 1) or 1)
    cibil = float(raw_data.get("cibil_score", 0) or 0)
    total_assets = sum(float(raw_data.get(col, 0) or 0) for col in ASSET_FIELD_NAMES)

    loan_to_income = loan_amount / max(income, 1.0)
    loan_to_assets = (loan_amount / total_assets) if total_assets > 0 else None

    annual_rate = float(
        CONSISTENCY_THRESHOLDS.get("assumed_annual_interest_rate", 0.095)
    )
    monthly_rate = annual_rate / 12.0
    n_months = max(loan_term, 1.0) * 12.0
    factor = (1.0 + monthly_rate) ** n_months
    annual_emi = (
        loan_amount * monthly_rate * factor / max(factor - 1.0, 1e-6)
    ) * 12.0
    emi_to_income = annual_emi / max(income, 1.0)

    financial_warnings: List[str] = []
    model_reliability_warnings: List[str] = []

    high_lti = float(CONSISTENCY_THRESHOLDS.get("high_loan_to_income_ratio", 8.0))
    elevated_lti = float(
        CONSISTENCY_THRESHOLDS.get("elevated_loan_to_income_ratio", 5.0)
    )
    high_eti = float(CONSISTENCY_THRESHOLDS.get("high_emi_to_income_ratio", 0.70))
    high_lta = float(CONSISTENCY_THRESHOLDS.get("high_loan_to_assets_ratio", 2.0))
    high_loan_amt = float(
        CONSISTENCY_THRESHOLDS.get("high_loan_amount_threshold", 30000000)
    )

    if loan_to_income > high_lti:
        financial_warnings.append(
            f"Requested loan-to-annual-income ratio ({loan_to_income:.2f}x) is unusually high."
        )
    elif loan_to_income > elevated_lti:
        financial_warnings.append(
            f"Requested loan amount is {loan_to_income:.2f}x your annual income, which represents an elevated leverage ratio."
        )

    if emi_to_income > high_eti:
        financial_warnings.append(
            f"Estimated annual EMI consumes {emi_to_income * 100:.0f}% of reported annual income (at an illustrative {annual_rate * 100:.1f}% p.a. rate)."
        )

    if total_assets == 0:
        if loan_amount > income:
            financial_warnings.append(
                "Zero declared assets with requested loan exceeding annual income; lender collateral requirements may apply."
            )
    elif loan_to_assets is not None and loan_to_assets > high_lta:
        financial_warnings.append(
            f"Requested loan amount ({format_indian_currency(loan_amount)}) is {loan_to_assets:.2f}x total declared assets ({format_indian_currency(total_assets)})."
        )

    if loan_amount >= high_loan_amt:
        financial_warnings.append(
            f"Requested loan amount ({format_indian_currency(loan_amount)}) is in the high-value lending bracket."
        )

    # Dataset-aware Out-Of-Distribution (OOD) checks across all numerical features
    if reference_stats:
        for field_name, stats in reference_stats.items():
            if field_name not in raw_data or field_name not in FIELD_RULES:
                continue
            val = float(raw_data[field_name])
            train_min = stats.get("min")
            train_max = stats.get("max")
            if train_min is None or train_max is None:
                continue

            rule = FIELD_RULES[field_name]
            is_curr = bool(rule.get("is_currency"))
            val_str = (
                format_indian_currency(val) if is_curr else format_indian_number(val)
            )
            min_str = (
                format_indian_currency(train_min)
                if is_curr
                else format_indian_number(train_min)
            )
            max_str = (
                format_indian_currency(train_max)
                if is_curr
                else format_indian_number(train_max)
            )

            if val < train_min:
                model_reliability_warnings.append(
                    f"{rule['label']} ({val_str}) is below the training dataset range ({min_str} to {max_str}); model reliability may be reduced."
                )
            elif val > train_max:
                model_reliability_warnings.append(
                    f"{rule['label']} ({val_str}) exceeds the training dataset range ({min_str} to {max_str}); model reliability may be reduced."
                )

    if 525 <= cibil <= 575:
        model_reliability_warnings.append(
            "CIBIL score sits near the synthetic training dataset boundary (550), where small tree threshold shifts can produce sharp or non-monotonic probability swings."
        )

    return {
        "financial_metrics": {
            "loan_to_income": round(loan_to_income, 2),
            "total_assets": round(total_assets, 2),
            "loan_to_assets": round(loan_to_assets, 2)
            if loan_to_assets is not None
            else None,
            "estimated_annual_emi": round(annual_emi, 2),
            "emi_to_income": round(emi_to_income, 4),
        },
        "financial_warnings": financial_warnings,
        "model_reliability_warnings": model_reliability_warnings,
    }


def get_validation_config_payload(
    reference_stats: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Return the centralized validation configuration and training range metadata."""
    return {
        **VALIDATION_CONFIG,
        "training_ranges": reference_stats or {},
    }
