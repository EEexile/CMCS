from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from .data import check_labels, check_scores


@dataclass
class Predictions:
    text: np.ndarray
    speech: np.ndarray
    fused: np.ndarray
    text_confidence: np.ndarray
    confidence: np.ndarray
    text_selected: np.ndarray
    selected: np.ndarray
    labels: np.ndarray


def select(confidence, fraction):
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be between 0 and 1")
    n = len(confidence)
    keep = n - int(n * Fraction(str(fraction)))
    order = np.argsort(-confidence, kind="stable")
    selected = np.zeros(n, dtype=bool)
    selected[order[keep:]] = True
    return selected


def _weights(y, *components):
    x = np.stack(components)
    labels = np.eye(x.shape[2])[y]

    def loss(w):
        logp = log_softmax(np.einsum("k,knc->nc", w, x), axis=1)
        grad = np.einsum("knc,nc->k", x, np.exp(logp) - labels) / len(y)
        return -np.mean(logp[np.arange(len(y)), y]), grad

    result = minimize(
        loss,
        np.full(len(x), 0.5),
        jac=True,
        method="L-BFGS-B",
        bounds=[(1e-6, 10.0)] + [(0.0, 10.0)] * (len(x) - 1),
        options={"maxiter": 300, "maxls": 70, "ftol": 1e-13, "gtol": 1e-9},
    )
    if not result.success and np.max(np.abs(result.jac)) >= 1e-5:
        raise RuntimeError(result.message)
    return result.x


@dataclass
class CMCS:
    inv_temperature: float
    text_mean: np.ndarray
    speech_mean: np.ndarray
    regression: np.ndarray
    weights: np.ndarray

    @classmethod
    def fit(cls, text, speech, labels):
        t, a = check_scores(text, speech)
        y = check_labels(labels, t.shape)
        inv = _weights(y, t)[0]
        p = softmax(t * inv, axis=1)
        u, v = p.mean(0), a.mean(0)
        x = p - u
        gram = x.T @ x
        ridge = 0.1 * np.trace(gram) / len(u) + 1e-8
        coef = np.linalg.solve(gram + ridge * np.eye(len(u)), x.T @ (a - v))
        residual = a - (x @ coef + v)
        return cls(inv, u, v, coef, _weights(y, t, residual))

    def predict(self, text, speech, fraction=0.2):
        t, a = check_scores(text, speech)
        if t.shape[1] != len(self.text_mean):
            raise ValueError("Class count differs from development data")
        p = softmax(t * self.inv_temperature, axis=1)
        expected = (p - self.text_mean) @ self.regression + self.speech_mean
        alpha, beta = self.weights
        fused = alpha * t + beta * (a - expected)

        original = t.argmax(1)
        confidence = softmax(fused, axis=1)[np.arange(len(t)), original]
        selected = select(confidence, fraction)
        labels = fused.argmax(1)
        return Predictions(
            text=original,
            speech=a.argmax(1),
            fused=labels,
            text_confidence=p.max(1),
            confidence=confidence,
            text_selected=select(p.max(1), fraction),
            selected=selected,
            labels=np.where(selected, labels, original),
        )
