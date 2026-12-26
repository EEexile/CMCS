from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax


@dataclass(frozen=True)
class Weights:
    inverse_temperature: float
    text: float
    speech: float

    def __post_init__(self):
        values = (self.inverse_temperature, self.text, self.speech)
        if not np.isfinite(values).all() or min(values[:2]) <= 0 or self.speech < 0:
            raise ValueError("Invalid calibration weights")


@dataclass(frozen=True)
class Predictions:
    text: np.ndarray
    speech: np.ndarray
    fused: np.ndarray
    text_confidence: np.ndarray
    confidence: np.ndarray
    text_selected: np.ndarray
    selected: np.ndarray
    labels: np.ndarray


def check_scores(text, speech):
    t, a = np.asarray(text), np.asarray(speech)
    if t.ndim != 2 or t.shape != a.shape or not len(t) or t.shape[1] < 2:
        raise ValueError("Expected matching, nonempty [utterances, classes] scores")
    if any(x.dtype.kind != "f" or not np.isfinite(x).all() for x in (t, a)):
        raise ValueError("Scores must be finite floating-point logits")
    return t, a


def check_labels(labels, shape):
    y = np.asarray(labels)
    if y.shape != (shape[0],) or y.dtype.kind not in "iu" or y.min() < 0 or y.max() >= shape[1]:
        raise ValueError("Expected a class index per utterance")
    return y.astype(np.int64, copy=False)


def fit_weights(text, speech, labels):
    """Fit text temperature and cross-modal weights on development logits."""
    t, a = check_scores(text, speech)
    y = check_labels(labels, t.shape)
    rows = np.arange(len(y))

    def fit(*scores):
        terms = np.stack(scores).astype(np.float64)

        def loss(w):
            lp = log_softmax(np.einsum("i,ijk->jk", w, terms), axis=1)
            residual = np.exp(lp)
            residual[rows, y] -= 1
            grad = np.einsum("jk,ijk->i", residual, terms) / len(y)
            return -lp[rows, y].mean(), grad

        result = minimize(
            loss,
            [1.0, 0.0][: len(scores)],
            jac=True,
            method="L-BFGS-B",
            bounds=[(1e-6, None), (0.0, None)][: len(scores)],
            options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 300},
        )
        if not result.success:
            raise RuntimeError(result.message)
        return result.x

    return Weights(*fit(t), *fit(t, a))


def select(confidence, fraction):
    fraction = Fraction(str(fraction))
    if not 0 <= fraction <= 1:
        raise ValueError("Selection fraction must lie in [0, 1]")
    n = len(confidence)
    order = np.argsort(-confidence, kind="stable")
    mask = np.zeros(n, dtype=bool)
    mask[order[n - int(n * fraction) :]] = True
    return mask


def predict(text, speech, weights, fraction=0.2):
    """Run once per MELD split or IEMOCAP session, without labels."""
    t, a = check_scores(text, speech)
    original = t.argmax(axis=1)
    rows = np.arange(len(t))
    calibrated = t.astype(np.float64) * weights.inverse_temperature
    combined = weights.text * t.astype(np.float64) + weights.speech * a.astype(np.float64)

    # Both scores refer to the original text label.
    baseline = softmax(calibrated, axis=1)[rows, original]
    confidence = softmax(combined, axis=1)[rows, original]
    chosen = select(confidence, fraction)
    fused = (t + a).argmax(axis=1)
    return Predictions(
        original,
        a.argmax(axis=1),
        fused,
        baseline,
        confidence,
        select(baseline, fraction),
        chosen,
        np.where(chosen, fused, original),
    )
