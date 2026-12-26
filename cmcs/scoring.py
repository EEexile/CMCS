from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.special import softmax

from .data import check_scores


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
        raise ValueError("Selection fraction must lie in [0, 1]")
    n = len(confidence)
    count = int(n * Fraction(str(fraction)))
    order = np.argsort(-confidence, kind="stable")
    selected = np.zeros(n, dtype=bool)
    selected[order[n - count :]] = True
    return selected


def predict(text, speech, weights, fraction=0.2):
    text, speech = check_scores(text, speech)
    original = text.argmax(axis=1)
    rows = np.arange(len(text))

    # Score the original text label with both modalities.
    scores = weights.text * text.astype(float) + weights.speech * speech.astype(float)
    confidence = softmax(scores, axis=1)[rows, original]
    selected = select(confidence, fraction)

    # Reclassify only the selected utterances.
    fused = (text + speech).argmax(axis=1)
    labels = np.where(selected, fused, original)

    baseline = softmax(text.astype(float) * weights.inverse_temperature, axis=1)[rows, original]
    return Predictions(
        text=original,
        speech=speech.argmax(axis=1),
        fused=fused,
        text_confidence=baseline,
        confidence=confidence,
        text_selected=select(baseline, fraction),
        selected=selected,
        labels=labels,
    )
