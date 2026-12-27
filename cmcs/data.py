from pathlib import Path

import numpy as np

from .scoring import check_scores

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
        labels = check_labels(data["labels"], text.shape) if "labels" in data else None
    if ids.dtype.kind != "U" or ids.shape != (len(text),) or len(set(ids)) != len(ids) or "" in ids:
        raise ValueError(f"{path}: expected unique utterance IDs")
    if text.shape[1] != len(CLASSES[dataset]):
        raise ValueError(f"{path}: wrong number of classes for {dataset}")
    return ids, text, speech, labels


def write_scores(path, ids, text, speech, labels=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = dict(ids=np.asarray(ids, dtype=str), text=text, speech=speech)
    if labels is not None:
        fields["labels"] = labels
    np.savez_compressed(path, **fields)
