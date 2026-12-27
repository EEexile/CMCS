from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from .scoring import cmcs, select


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


def predict(text, speech, weights, fraction=0.2):
    """Collect CMCS and baseline predictions for the same utterances."""
    text, speech = np.asarray(text), np.asarray(speech)
    labels, confidence, selected = cmcs(text, speech, weights.text, weights.speech, fraction)
    original = text.argmax(axis=1)
    probs = softmax(text.astype(float) * weights.inverse_temperature, axis=1)
    baseline = probs[np.arange(len(text)), original]
    return Predictions(
        text=original,
        speech=speech.argmax(axis=1),
        fused=(text + speech).argmax(axis=1),
        text_confidence=baseline,
        confidence=confidence,
        text_selected=select(baseline, fraction),
        selected=selected,
        labels=labels,
    )


def classification(y, labels, classes):
    cm = np.bincount(y * classes + labels, minlength=classes**2).reshape(classes, classes)
    true = cm.sum(axis=1)
    pred = cm.sum(axis=0)
    hits = cm.diagonal()
    denom = true + pred
    f1 = np.divide(2 * hits, denom, out=np.zeros(classes), where=denom > 0)
    return {
        "accuracy": 100 * hits.sum() / len(y),
        "ua": 100 * (hits[true > 0] / true[true > 0]).mean(),
        "wf1": 100 * (true @ f1) / len(y),
    }


def risk(error, confidence):
    ordered = error[np.argsort(-confidence, kind="stable")]
    return np.cumsum(ordered) / np.arange(1, len(ordered) + 1)


def evaluate(y, pred, classes):
    all_rows = np.ones(len(y), dtype=bool)
    choices = {
        "text": (pred.text, ~all_rows),
        "speech": (pred.speech, all_rows),
        "full_fusion": (pred.fused, all_rows),
        "text_select": (np.where(pred.text_selected, pred.fused, pred.text), pred.text_selected),
        "cmcs_speech": (np.where(pred.selected, pred.speech, pred.text), pred.selected),
        "cmcs_select": (pred.labels, pred.selected),
    }
    error = pred.text != y
    for name, (labels, selected) in choices.items():
        fixed = int(np.count_nonzero(error & (labels == y)))
        spoiled = int(np.count_nonzero(~error & (labels != y)))
        row = dict(
            method=name,
            samples=len(y),
            selected=int(selected.sum()),
            errors_found=int(np.count_nonzero(selected & error)),
            changed=int(np.count_nonzero(labels != pred.text)),
            fixed=fixed,
            new_errors=spoiled,
            net=fixed - spoiled,
        )
        yield {**row, **classification(y, labels, classes)}


def screening(y, pred):
    error = pred.text != y
    speech_ok = pred.speech == y
    for name, scores, chosen in [
        ("text", pred.text_confidence, pred.text_selected),
        ("cmcs", pred.confidence, pred.selected),
    ]:
        yield dict(
            method=name,
            selected=int(chosen.sum()),
            text_errors=int(error.sum()),
            errors_found=int(error[chosen].sum()),
            error_recall=float(chosen[error].mean()) if error.any() else None,
            speech_correct=int((error & speech_ok).sum()),
            found_speech_correct=int((chosen & error & speech_ok).sum()),
            found_both_wrong=int((chosen & error & ~speech_ok).sum()),
            retained_error=float(error[~chosen].mean()) if not chosen.all() else None,
            aurc=float(risk(error, scores).mean()),
        )
