from fractions import Fraction

import numpy as np
from scipy.special import softmax


def cmcs(text, speech, alpha, beta, fraction=0.2):
    """Return emotion labels, confidence in the text labels and the selection mask."""
    text, speech = check_scores(text, speech)
    if not np.isfinite([alpha, beta]).all() or alpha <= 0 or beta < 0:
        raise ValueError("Expected alpha > 0 and beta >= 0")

    labels = text.argmax(axis=1)
    scores = alpha * text.astype(float) + beta * speech.astype(float)
    confidence = softmax(scores, axis=1)[np.arange(len(text)), labels]
    selected = select(confidence, fraction)

    fused = text[selected] + speech[selected]
    labels[selected] = fused.argmax(axis=1)
    return labels, confidence, selected


def check_scores(text, speech):
    text, speech = np.asarray(text), np.asarray(speech)
    if text.ndim != 2 or text.shape != speech.shape or not len(text) or text.shape[1] < 2:
        raise ValueError("Expected matching, nonempty [utterances, classes] scores")
    if any(x.dtype.kind != "f" or not np.isfinite(x).all() for x in (text, speech)):
        raise ValueError("Scores must be finite floating-point logits")
    return text, speech


def select(confidence, fraction):
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be between 0 and 1")
    n = len(confidence)
    keep = n - int(n * Fraction(str(fraction)))
    order = np.argsort(-confidence, kind="stable")
    selected = np.zeros(n, dtype=bool)
    selected[order[keep:]] = True
    return selected
