from pathlib import Path

import numpy as np


CLASSES = {
    "meld": ("anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"),
    "iemocap": ("ang", "hap", "neu", "sad"),
}


def check_labels(labels, shape):
    y = np.asarray(labels)
    if y.shape != (shape[0],) or y.dtype.kind not in "iu" or y.min() < 0 or y.max() >= shape[1]:
        raise ValueError("Expected a class index per utterance")
    return y.astype(np.int64, copy=False)


def read_scores(path, dataset):
    with np.load(path, allow_pickle=False) as data:
        ids = data["ids"]
        text, speech = check_scores(data["text"], data["speech"])
        labels = check_labels(data["labels"], text.shape)
    if ids.dtype.kind != "U" or ids.shape != (len(text),) or len(set(ids)) != len(ids) or "" in ids:
        raise ValueError(f"{path}: expected unique utterance IDs")
    if text.shape[1] != len(CLASSES[dataset]):
        raise ValueError(f"{path}: wrong number of classes for {dataset}")
    return ids, text, speech, labels


def write_scores(path, ids, text, speech, labels):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = dict(ids=np.asarray(ids, dtype=str), text=text, speech=speech)
    fields["labels"] = labels
    np.savez_compressed(path, **fields)


def check_scores(text, speech):
    text, speech = np.asarray(text), np.asarray(speech)
    if text.ndim != 2 or text.shape != speech.shape or not len(text) or text.shape[1] < 2:
        raise ValueError("Expected matching, nonempty [utterances, classes] scores")
    if any(x.dtype.kind != "f" or not np.isfinite(x).all() for x in (text, speech)):
        raise ValueError("Scores must be finite floating-point logits")
    return text.astype(float, copy=False), speech.astype(float, copy=False)
