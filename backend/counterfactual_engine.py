"""Real counterfactual simulation engine backed by the active ML model & preprocessor."""

from typing import Any, Callable, Dict, List

import pandas as pd

from backend.financial_utils import (
    compute_financial_profile,
    format_indian_currency,
)
from backend.validation import (
    FIELD_RULES,
    LoanApplication,
    analyze_financial_consistency,
)


def _predict_single(
    model: Any,
    prepare_input_fn: Callable[[Dict[str, Any]], pd.DataFrame],
    application_data: Dict[str, Any],
) -> float:
    """Validate, preprocess, and execute real ML inference returning Approved probability (0..1)."""
    validated = LoanApplication(**application_data).model_dump()
    processed_df = prepare_input_fn(validated)
    probs = model.predict_proba(processed_df)[0]
    return float(probs[1])


def simulate_what_if_scenario(
    model: Any,
    prepare_input_fn: Callable[[Dict[str, Any]], pd.DataFrame],
    original_data: Dict[str, Any],
    simulated_data: Dict[str, Any],
    reference_stats: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Run real model inference comparing original vs user-adjusted parameters."""
    orig_valid = LoanApplication(**original_data).model_dump()
    sim_valid = LoanApplication(**simulated_data).model_dump()

    # Batch both rows through the exact preprocessor and model for consistency
    orig_df = prepare_input_fn(orig_valid)
    sim_df = prepare_input_fn(sim_valid)
    combined_df = pd.concat([orig_df, sim_df], ignore_index=True)
    probs = model.predict_proba(combined_df)

    orig_prob_raw = float(probs[0][1])
    sim_prob_raw = float(probs[1][1])

    orig_prob_pct = round(orig_prob_raw * 100.0, 2)
    sim_prob_pct = round(sim_prob_raw * 100.0, 2)
    delta_pct = round((sim_prob_raw - orig_prob_raw) * 100.0, 2)

    orig_pred = "Approved" if orig_prob_raw >= 0.5 else "Rejected"
    sim_pred = "Approved" if sim_prob_raw >= 0.5 else "Rejected"

    sim_profile = compute_financial_profile(sim_valid)
    consistency = analyze_financial_consistency(sim_valid, reference_stats=reference_stats)

    return {
        "original": {
            "prediction": orig_pred,
            "approval_probability": orig_prob_pct,
            "rejection_probability": round(100.0 - orig_prob_pct, 2),
        },
        "simulated": {
            "prediction": sim_pred,
            "approval_probability": sim_prob_pct,
            "rejection_probability": round(100.0 - sim_prob_pct, 2),
            "cibil_score": sim_valid["cibil_score"],
            "loan_amount": sim_valid["loan_amount"],
            "loan_term": sim_valid["loan_term"],
        },
        "probability_difference": delta_pct,
        "status_changed": orig_pred != sim_pred,
        "affordability_metrics": {
            "loan_to_income": sim_profile["loan_to_income"],
            "total_assets": float(sim_profile["total_assets"]),
            "loan_to_assets": sim_profile["loan_to_asset_ratio"],
            "emi_to_income": sim_profile["emi_to_income"],
            "estimated_monthly_emi": sim_profile["estimated_monthly_emi"],
            "estimated_annual_emi": sim_profile["estimated_annual_emi"],
        },
        "financial_warnings": consistency["financial_warnings"],
        "model_reliability_warnings": consistency["model_reliability_warnings"],
    }


def _round_loan_step(amount: float, min_val: int, max_val: int) -> int:
    """Round candidate loan amount cleanly to ₹10,000 (or ₹1,000 near minimum)."""
    step = 10000 if amount >= 50000 else 1000
    rounded = int(round(amount / step) * step)
    return max(min_val, min(max_val, rounded))


def generate_counterfactual_scenarios(
    model: Any,
    prepare_input_fn: Callable[[Dict[str, Any]], pd.DataFrame],
    original_data: Dict[str, Any],
    reference_stats: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Generate and evaluate realistic counterfactual candidates using actual ML inference."""
    base = LoanApplication(**original_data).model_dump()
    orig_prob_raw = _predict_single(model, prepare_input_fn, base)
    orig_prob_pct = round(orig_prob_raw * 100.0, 2)
    orig_pred = "Approved" if orig_prob_raw >= 0.5 else "Rejected"

    loan_min = int(FIELD_RULES["loan_amount"]["min"])
    loan_max = int(FIELD_RULES["loan_amount"]["max"])
    term_min = int(FIELD_RULES["loan_term"]["min"])
    term_max = int(FIELD_RULES["loan_term"]["max"])
    cibil_max = int(FIELD_RULES["cibil_score"]["max"])

    candidates: List[Dict[str, Any]] = []
    seen_keys = set()

    def _add_candidate(
        cand_type: str,
        title: str,
        description: str,
        changes: Dict[str, int],
        primary_field: str,
        alt_label: str,
    ) -> None:
        merged = {**base, **changes}
        key = (
            merged["cibil_score"],
            merged["loan_amount"],
            merged["loan_term"],
        )
        base_key = (base["cibil_score"], base["loan_amount"], base["loan_term"])
        if key == base_key or key in seen_keys:
            return
        try:
            valid_payload = LoanApplication(**merged).model_dump()
        except Exception:
            return
        seen_keys.add(key)
        candidates.append(
            {
                "type": cand_type,
                "title": title,
                "description": description,
                "primary_field": primary_field,
                "alternative_value": alt_label,
                "changes": changes,
                "payload": valid_payload,
            }
        )

    # 1. Realistic Loan Amount reductions
    for pct in (0.90, 0.80, 0.70, 0.60, 0.50):
        cand_loan = _round_loan_step(base["loan_amount"] * pct, loan_min, loan_max)
        if cand_loan < base["loan_amount"]:
            reduction_pct = round((1 - cand_loan / base["loan_amount"]) * 100)
            _add_candidate(
                "loan_amount",
                f"Reduce Loan Amount to {format_indian_currency(cand_loan)}",
                f"Lower requested borrowing by ~{reduction_pct}% to reduce EMI and leverage.",
                {"loan_amount": cand_loan},
                "loan_amount",
                format_indian_currency(cand_loan),
            )

    # 2. Realistic Loan Repayment Term adjustments
    for cand_term in (3, 4, 5, 7, 10, 12, 15, 20, 25):
        if term_min <= cand_term <= term_max and cand_term != base["loan_term"]:
            direction = "Extend" if cand_term > base["loan_term"] else "Shorten"
            _add_candidate(
                "loan_term",
                f"{direction} Loan Term to {cand_term} Years",
                f"Adjust repayment period from {base['loan_term']} to {cand_term} years.",
                {"loan_term": cand_term},
                "loan_term",
                f"{cand_term} years",
            )

    # 3. Hypothetical Future CIBIL Score improvements
    cibil_targets = sorted(
        {
            target
            for target in (
                min(cibil_max, base["cibil_score"] + 50),
                min(cibil_max, base["cibil_score"] + 100),
                650,
                700,
                750,
                800,
            )
            if target > base["cibil_score"] and target <= cibil_max
        }
    )
    for target_cibil in cibil_targets:
        _add_candidate(
            "cibil_score",
            f"Improve CIBIL Score to {target_cibil}",
            f"Build credit history from {base['cibil_score']} to {target_cibil} before applying.",
            {"cibil_score": target_cibil},
            "cibil_score",
            str(target_cibil),
        )

    # 4. Combined realistic scenario (moderate loan reduction + target CIBIL >= 700)
    combo_loan = _round_loan_step(base["loan_amount"] * 0.80, loan_min, loan_max)
    combo_cibil = min(cibil_max, max(base["cibil_score"] + 60, 700))
    if combo_loan < base["loan_amount"] or combo_cibil > base["cibil_score"]:
        _add_candidate(
            "combined",
            f"CIBIL {combo_cibil} + Loan {format_indian_currency(combo_loan)}",
            "Combine gradual credit improvement with a ~20% lower borrowing amount.",
            {"cibil_score": combo_cibil, "loan_amount": combo_loan},
            "combined",
            f"CIBIL {combo_cibil}, Loan {format_indian_currency(combo_loan)}",
        )

    if not candidates:
        return {
            "beneficial_scenarios_found": False,
            "scenarios": [],
            "best_by_field": {},
            "note": "No valid counterfactual parameter adjustments were available within limits.",
        }

    # Execute batched actual model inference across all valid counterfactual candidates
    proc_frames = [prepare_input_fn(item["payload"]) for item in candidates]
    batch_df = pd.concat(proc_frames, ignore_index=True)
    batch_probs = model.predict_proba(batch_df)

    evaluated: List[Dict[str, Any]] = []
    best_by_field: Dict[str, Dict[str, Any]] = {}

    for item, prob_row in zip(candidates, batch_probs):
        sim_prob_raw = float(prob_row[1])
        sim_prob_pct = round(sim_prob_raw * 100.0, 2)
        delta_pct = round((sim_prob_raw - orig_prob_raw) * 100.0, 2)
        sim_pred = "Approved" if sim_prob_raw >= 0.5 else "Rejected"

        if delta_pct <= 0.1 and not (orig_pred == "Rejected" and sim_pred == "Approved"):
            continue

        consistency = analyze_financial_consistency(
            item["payload"],
            reference_stats=reference_stats,
        )
        result_entry = {
            "type": item["type"],
            "title": item["title"],
            "description": item["description"],
            "primary_field": item["primary_field"],
            "alternative_value": item["alternative_value"],
            "changes": item["changes"],
            "original_prediction": orig_pred,
            "original_probability": orig_prob_pct,
            "simulated_prediction": sim_pred,
            "simulated_probability": sim_prob_pct,
            "probability_difference": delta_pct,
            "flips_to_approved": orig_pred == "Rejected" and sim_pred == "Approved",
            "ood_warnings": consistency["model_reliability_warnings"],
        }
        evaluated.append(result_entry)

        field_key = item["primary_field"]
        prev_best = best_by_field.get(field_key)
        if prev_best is None or (
            result_entry["flips_to_approved"],
            result_entry["probability_difference"],
        ) > (
            prev_best["flips_to_approved"],
            prev_best["probability_difference"],
        ):
            best_by_field[field_key] = result_entry

    # Sort by approval flip first, then probability gain, then fewer changes
    evaluated.sort(
        key=lambda r: (
            r["flips_to_approved"],
            r["probability_difference"],
            -len(r["changes"]),
        ),
        reverse=True,
    )

    # Pick diverse top scenarios (at most one per type unless fewer types exist, up to 4)
    selected: List[Dict[str, Any]] = []
    seen_types = set()
    for item in evaluated:
        if item["type"] not in seen_types:
            selected.append(item)
            seen_types.add(item["type"])
        if len(selected) >= 4:
            break
    if len(selected) < 4:
        for item in evaluated:
            if item not in selected:
                selected.append(item)
            if len(selected) >= 4:
                break

    return {
        "beneficial_scenarios_found": len(selected) > 0,
        "scenarios": selected,
        "best_by_field": best_by_field,
        "note": (
            None
            if selected
            else (
                "No tested single-step adjustment produced a meaningful approval "
                "probability increase for this application."
            )
        ),
    }
