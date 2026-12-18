"""End-to-End Reproducible Pipeline Runner for LoanWise AI Model 2.0."""

from backend.ml.evaluate_xai_fairness import run_xai_and_fairness_evaluation
from backend.ml.generate_synthetic_data import run_dataset_expansion
from backend.ml.promote_model import promote_v2_if_valid
from backend.ml.train_and_evaluate import run_training_and_evaluation


def main() -> None:
    print("[1/4] Running Phase 2: Dataset Expansion & Quality Validation...")
    quality = run_dataset_expansion()
    if not quality.get("quality_passed"):
        raise RuntimeError("Dataset quality checks failed; aborting training.")

    print("[2/4] Running Phases 3-6: Unified Preprocessing, Training, Calibration & Evaluation...")
    run_training_and_evaluation()

    print("[3/4] Running Phases 8-9: SHAP, LIME & Fairlearn Evaluation...")
    run_xai_and_fairness_evaluation()

    print("[4/4] Running Phase 11: Validation Gate & Model Promotion...")
    promote_v2_if_valid()
    print("LoanWise AI Model 2.0 pipeline completed successfully.")


if __name__ == "__main__":
    main()
