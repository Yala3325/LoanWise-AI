"""Phase 13: Independent Python Reference Verification of JS EMI & Stress Calculators."""

import json
import subprocess
from pathlib import Path
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent.parent


def _python_ref_emi(P: float, annual_rate_pct: float, years: int, monthly_inc: float, existing_emi: float, expenses: float):
    n = years * 12
    r = annual_rate_pct / 12.0 / 100.0
    if P == 0:
        emi = 0.0
    elif r == 0:
        emi = P / n
    else:
        f = (1.0 + r) ** n
        emi = P * r * f / (f - 1.0)
    tot_repay = emi * n
    tot_int = max(0.0, tot_repay - P)
    tot_debt = emi + existing_emi
    rem = monthly_inc - tot_debt - expenses
    dti = (tot_debt / monthly_inc) * 100.0 if monthly_inc > 0 else None
    return {
        "monthlyEmi": round(emi, 2),
        "totalInterest": round(tot_int, 2),
        "totalRepayment": round(tot_repay, 2),
        "remainingMonthlyIncome": round(rem, 2),
        "debtToIncomePct": round(dti, 2) if dti is not None else None,
    }


def _run_js_emi(payload: dict) -> dict:
    script = (
        "import { calculateReducingBalanceEmi, calculateFinancialStress } from './src/utils/financialCalculators.js';"
        f"const inp = {json.dumps(payload)};"
        "const out = inp.mode === 'stress' ? calculateFinancialStress(inp.args) : calculateReducingBalanceEmi(inp.args);"
        "console.log(JSON.stringify(out));"
    )
    res = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        cwd=str(BASE_DIR / "frontend"),
        capture_output=True, text=True, check=True, timeout=15
    )
    return json.loads(res.stdout.strip())


@pytest.mark.parametrize(
    "principal,rate,years,inc,existing,exp",
    [
        (1000000, 12.0, 1, 200000, 10000, 40000),
        (1200000, 0.0, 1, 150000, 0, 30000),
        (4500000, 8.375, 25, 180000, 15000, 35000),
        (50000000, 14.25, 30, 833333, 50000, 120000),
        (10000, 9.5, 1, 5000, 0, 2000),
    ],
)
def test_audit_js_emi_matches_independent_python_reference(principal, rate, years, inc, existing, exp):
    ref = _python_ref_emi(principal, rate, years, inc, existing, exp)
    js_out = _run_js_emi({
        "mode": "emi",
        "args": {
            "principal": principal,
            "annualRatePct": rate,
            "tenureYears": years,
            "monthlyIncome": inc,
            "existingMonthlyEmis": existing,
            "monthlyExpenses": exp,
        },
    })
    assert abs(js_out["monthlyEmi"] - ref["monthlyEmi"]) <= 0.02
    assert abs(js_out["totalInterest"] - ref["totalInterest"]) <= 0.05
    assert abs(js_out["totalRepayment"] - ref["totalRepayment"]) <= 0.05
    assert abs(js_out["remainingMonthlyIncome"] - ref["remainingMonthlyIncome"]) <= 0.05
    assert abs(js_out["debtToIncomePct"] - ref["debtToIncomePct"]) <= 0.02


def test_audit_js_stress_matches_independent_python_shock_math():
    args = {
        "principal": 3000000, "baseAnnualRatePct": 9.0, "tenureYears": 10,
        "baseMonthlyIncome": 120000, "baseExistingEmis": 10000, "baseMonthlyExpenses": 30000,
        "incomeReductionPct": 25, "expenseIncreasePct": 15, "rateHikePct": 2.0,
        "additionalMonthlyDebt": 5000, "disruptionMonths": 3,
    }
    js_out = _run_js_emi({"mode": "stress", "args": args})
    ref_stressed = _python_ref_emi(3000000, 11.0, 10, 90000, 15000, 34500)
    assert abs(js_out["stressed"]["monthlyEmi"] - ref_stressed["monthlyEmi"]) <= 0.02
    assert abs(js_out["stressed"]["remainingMonthlyIncome"] - ref_stressed["remainingMonthlyIncome"]) <= 0.05
    assert js_out["hasNegativeBalance"] is True
