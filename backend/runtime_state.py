"""Shared in-process runtime state for active ML bundle metadata and live latency metrics."""

from collections import deque
from typing import Any, Dict, List
import math

LATENCY_SAMPLES_MS: deque[float] = deque(maxlen=250)

_MODEL_STATE: Dict[str, Any] = {
    "model": None,
    "preprocessor": None,
    "model_meta": {},
    "reference_stats": None,
    "model_name": "Unavailable",
    "model_version": "unavailable",
    "feature_names": [],
    "model_available": False,
}


def set_model_bundle_state(
    *,
    model: Any,
    preprocessor: Any,
    model_meta: Dict[str, Any],
    reference_stats: Dict[str, Any] | None,
    model_name: str,
    model_version: str,
    feature_names: List[str],
    model_available: bool,
) -> None:
    """Register loaded model artifacts from app startup for routers without circular imports."""
    _MODEL_STATE.update(
        {
            "model": model,
            "preprocessor": preprocessor,
            "model_meta": dict(model_meta or {}),
            "reference_stats": reference_stats,
            "model_name": model_name,
            "model_version": model_version,
            "feature_names": list(feature_names or []),
            "model_available": bool(model_available),
        }
    )


def get_model_bundle_state() -> Dict[str, Any]:
    """Return active in-process model bundle metadata."""
    return _MODEL_STATE


def record_prediction_latency(latency_ms: float) -> None:
    """Record a single real prediction latency sample in milliseconds."""
    if math.isfinite(latency_ms) and latency_ms >= 0:
        LATENCY_SAMPLES_MS.append(round(float(latency_ms), 2))


def get_latency_summary() -> Dict[str, Any]:
    """Summarize observed recent live prediction latencies without fabricating numbers."""
    samples = list(LATENCY_SAMPLES_MS)
    if not samples:
        return {
            "sample_count": 0,
            "mean_ms": None,
            "p95_ms": None,
            "max_ms": None,
            "last_ms": None,
        }
    sorted_vals = sorted(samples)
    p95_idx = min(len(sorted_vals) - 1, int(math.ceil(0.95 * len(sorted_vals))) - 1)
    return {
        "sample_count": len(samples),
        "mean_ms": round(sum(samples) / len(samples), 2),
        "p95_ms": round(sorted_vals[p95_idx], 2),
        "max_ms": round(max(samples), 2),
        "last_ms": round(samples[-1], 2),
    }
