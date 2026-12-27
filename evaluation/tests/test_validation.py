"""Phase 12: Independent Boundary, Data Type & Malformed Input Validation Audit Tests."""

import json
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.validation import LoanApplication

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CFG = json.loads((BASE_DIR / "shared" / "loan_validation_config.json").read_text(encoding="utf-8"))

VALID = {
    "education": "Graduate",
    "self_employed": "No",
    "no_of_dependents": 2,
    "income_annum": 1800000,
    "loan_amount": 3600000,
    "loan_term": 10,
    "cibil_score": 740,
    "residential_assets_value": 4000000,
    "commercial_assets_value": 1000000,
    "bank_asset_value": 800000,
}


@pytest.mark.parametrize(
    "field",
    [
        "no_of_dependents", "income_annum", "loan_amount", "loan_term", "cibil_score",
        "residential_assets_value", "commercial_assets_value", "bank_asset_value",
    ],
)
def test_audit_numerical_boundaries_strict(field):
    fmin = CFG["fields"][field]["min"]
    fmax = CFG["fields"][field]["max"]

    # Exact min & max pass
    assert LoanApplication(**{**VALID, field: fmin}) is not None
    assert LoanApplication(**{**VALID, field: fmax}) is not None

    # min - 1 & max + 1 fail
    with pytest.raises(ValidationError):
        LoanApplication(**{**VALID, field: fmin - 1})
    with pytest.raises(ValidationError):
        LoanApplication(**{**VALID, field: fmax + 1})


@pytest.mark.parametrize(
    "bad_patch",
    [
        {"income_annum": 59999},
        {"loan_amount": 9999},
        {"cibil_score": 299},
        {"cibil_score": 901},
        {"loan_term": 0},
        {"loan_term": 31},
        {"no_of_dependents": -1},
        {"no_of_dependents": 11},
        {"residential_assets_value": -100},
        {"commercial_assets_value": -1},
        {"bank_asset_value": -50},
        {"education": "PhD"},
        {"self_employed": "Maybe"},
        {"income_annum": "1800000"},
        {"income_annum": 1800000.5},
        {"cibil_score": True},
        {"income_annum": float("nan")},
        {"income_annum": float("inf")},
        {"income_annum": ""},
        {"luxury_assets_value": 500000},
        {"unexpected_extra": 123},
    ],
)
def test_audit_rejects_malformed_types_and_extra_fields(bad_patch):
    with pytest.raises(ValidationError):
        LoanApplication(**{**VALID, **bad_patch})
