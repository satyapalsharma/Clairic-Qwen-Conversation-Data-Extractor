"""Clairic-style Statistical Calibration (`p_null` binary gate & slot confidence).

Implements zero-dependency 1D golden-section NLL minimization for Temperature Scaling
so calibrated `p_null` and `confidence` match empirical probabilities without requiring SciPy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Iterable, Optional, Sequence


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float, eps: float = 1e-6) -> float:
    clamped = min(max(p, eps), 1.0 - eps)
    return math.log(clamped / (1.0 - clamped))


def _golden_section_minimize(
    fn,
    low: float,
    high: float,
    tol: float = 1e-6,
    max_iter: int = 96,
) -> float:
    """Deterministic 1D minimizer on `[low, high]` using pure Python `math`."""
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0  # ~0.6180339887
    inv_phi2 = (3.0 - math.sqrt(5.0)) / 2.0  # ~0.3819660112

    a, b = low, high
    h = b - a
    if h <= tol:
        return 0.5 * (a + b)

    c = a + inv_phi2 * h
    d = a + inv_phi * h
    yc = fn(c)
    yd = fn(d)

    for _ in range(max_iter):
        if (b - a) <= tol:
            break
        if yc < yd:
            b = d
            d = c
            yd = yc
            h = inv_phi * h
            c = a + inv_phi2 * h
            yc = fn(c)
        else:
            a = c
            c = d
            yc = yd
            h = inv_phi * h
            d = a + inv_phi * h
            yd = fn(d)

    return 0.5 * (a + b)


@dataclass
class SlotCalibrator:
    """Per-slot calibration parameters for `p_null` and sequence confidence."""

    slot_name: str
    null_temperature: float = 1.0
    null_bias: float = 0.0
    confidence_temperature: float = 1.0

    def calibrate_p_null_from_logprobs(
        self,
        logprob_null: Optional[float],
        logprob_val: Optional[float],
        sampled_is_null: bool,
    ) -> float:
        """Computes calibrated `p_null` from step-0 token logprobs of `NULL` vs `VAL`.

        Because GBNF constrains token 0 of nullable slots strictly to `NULL` vs `VAL`,
        their log-odds `delta = logprob(NULL) - logprob(VAL)` captures exact model belief!
        """
        if logprob_null is not None and logprob_val is not None:
            delta = logprob_null - logprob_val
        elif logprob_null is not None:
            p_raw = min(max(math.exp(logprob_null), 1e-6), 1.0 - 1e-6)
            delta = _logit(p_raw)
        elif logprob_val is not None:
            p_val = min(max(math.exp(logprob_val), 1e-6), 1.0 - 1e-6)
            delta = _logit(1.0 - p_val)
        else:
            # Fallback if backend did not return top-k token probabilities
            return 0.88 if sampled_is_null else 0.12

        scaled = (delta / max(self.null_temperature, 1e-3)) + self.null_bias
        return round(_sigmoid(scaled), 4)

    def calibrate_sequence_confidence(self, token_logprobs: Sequence[float]) -> float:
        """Computes length-normalized (geometric mean) temperature-scaled slot confidence."""
        if not token_logprobs:
            return 0.75
        temp = max(self.confidence_temperature, 1e-3)
        # Map mean per-token logprob through temperature scaling in log-odds space
        mean_lp = sum(token_logprobs) / len(token_logprobs)
        raw_prob = min(max(math.exp(mean_lp), 1e-6), 1.0 - 1e-6)
        scaled_logit = _logit(raw_prob) / temp
        return round(_sigmoid(scaled_logit), 4)

    def fit_null_gate(
        self,
        log_odds_samples: Sequence[float],
        true_is_null: Sequence[bool],
    ) -> dict[str, float]:
        """Fits `null_temperature` (and minor intercept bias) minimizing binary NLL on held-out set."""
        if len(log_odds_samples) != len(true_is_null) or not log_odds_samples:
            raise ValueError("Calibration samples must be non-empty and equal length.")

        ys = [1.0 if flag else 0.0 for flag in true_is_null]
        before_ece = expected_calibration_error(
            [_sigmoid(d) for d in log_odds_samples],
            ys,
        )

        def nll_for_log_temp(log_t: float) -> float:
            t = math.exp(log_t)
            total = 0.0
            for d, y in zip(log_odds_samples, ys):
                p = min(max(_sigmoid(d / t), 1e-7), 1.0 - 1e-7)
                total -= y * math.log(p) + (1.0 - y) * math.log(1.0 - p)
            return total / len(ys)

        best_log_t = _golden_section_minimize(nll_for_log_temp, low=-2.0, high=2.5)
        best_t = math.exp(best_log_t)

        # Fit small additive bias at optimal temperature
        def nll_for_bias(b: float) -> float:
            total = 0.0
            for d, y in zip(log_odds_samples, ys):
                p = min(max(_sigmoid((d / best_t) + b), 1e-7), 1.0 - 1e-7)
                total -= y * math.log(p) + (1.0 - y) * math.log(1.0 - p)
            return total / len(ys)

        best_b = _golden_section_minimize(nll_for_bias, low=-1.5, high=1.5)

        self.null_temperature = round(best_t, 5)
        self.null_bias = round(best_b, 5)

        after_ece = expected_calibration_error(
            [_sigmoid((d / self.null_temperature) + self.null_bias) for d in log_odds_samples],
            ys,
        )
        return {
            "null_temperature": self.null_temperature,
            "null_bias": self.null_bias,
            "ece_before": round(before_ece, 5),
            "ece_after": round(after_ece, 5),
        }

    def fit_confidence_temperature(
        self,
        raw_confidences: Sequence[float],
        is_correct: Sequence[bool],
    ) -> dict[str, float]:
        """Fits `confidence_temperature` so slot confidence aligns with empirical slot accuracy."""
        if len(raw_confidences) != len(is_correct) or not raw_confidences:
            raise ValueError("Confidence calibration inputs must be non-empty and equal length.")

        logits = [_logit(p) for p in raw_confidences]
        ys = [1.0 if ok else 0.0 for ok in is_correct]
        before_ece = expected_calibration_error(raw_confidences, ys)

        def nll_for_log_temp(log_t: float) -> float:
            t = math.exp(log_t)
            total = 0.0
            for lgt, y in zip(logits, ys):
                p = min(max(_sigmoid(lgt / t), 1e-7), 1.0 - 1e-7)
                total -= y * math.log(p) + (1.0 - y) * math.log(1.0 - p)
            return total / len(ys)

        best_log_t = _golden_section_minimize(nll_for_log_temp, low=-2.0, high=2.5)
        self.confidence_temperature = round(math.exp(best_log_t), 5)

        after_probs = [_sigmoid(lgt / self.confidence_temperature) for lgt in logits]
        after_ece = expected_calibration_error(after_probs, ys)
        return {
            "confidence_temperature": self.confidence_temperature,
            "ece_before": round(before_ece, 5),
            "ece_after": round(after_ece, 5),
        }


def expected_calibration_error(
    probs: Sequence[float],
    labels: Sequence[float],
    num_bins: int = 10,
) -> float:
    """Computes standard binned Expected Calibration Error (ECE)."""
    n = len(probs)
    if n == 0:
        return 0.0
    bins: list[list[tuple[float, float]]] = [[] for _ in range(num_bins)]
    for p, y in zip(probs, labels):
        idx = min(int(p * num_bins), num_bins - 1)
        bins[idx].append((p, y))

    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_p = sum(x[0] for x in bucket) / len(bucket)
        avg_y = sum(x[1] for x in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_p - avg_y)
    return ece


class CalibrationStore:
    """Manages saving and loading per-slot calibration tables (`calibration.json`)."""

    def __init__(self, calibrators: Optional[dict[str, SlotCalibrator]] = None) -> None:
        self.calibrators: dict[str, SlotCalibrator] = calibrators or {}

    def get(self, slot_name: str) -> SlotCalibrator:
        if slot_name not in self.calibrators:
            self.calibrators[slot_name] = SlotCalibrator(slot_name=slot_name)
        return self.calibrators[slot_name]

    def save(self, path: str | Path) -> None:
        payload = {name: asdict(cal) for name, cal in self.calibrators.items()}
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationStore":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        cals = {name: SlotCalibrator(**vals) for name, vals in raw.items()}
        return cls(calibrators=cals)

    @classmethod
    def default_for_slots(cls, slot_names: Iterable[str]) -> "CalibrationStore":
        return cls({s: SlotCalibrator(slot_name=s) for s in slot_names})
