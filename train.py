import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from transformers import RobertaTokenizer

from cmcs.corpus import pack_text, read_manifest
from cmcs.data import CLASSES, write_scores
from cmcs.models import speech_features
from cmcs.training import train_speech, train_text


def splits(dataset):
    if dataset == "meld":
        return [("dev", "test")]
    return list(combinations("12345", 1)) + list(combinations("12345", 2))


def export(dataset, scores, ids, parts, labels, predictions):
    def save(name, idx, text, speech):
        write_scores(scores / f"{name}.npz", ids[idx], text, speech, labels[idx])

    if dataset == "meld":
        idx, t, a = predictions["dev", "test"]
        for split in ("dev", "test"):
            mask = parts[idx] == split
            save(f"meld_{split}", idx[mask], t[mask], a[mask])
        return

    for fold in "12345":
        save(f"fold{fold}_test", *predictions[(fold,)])
        dev_text = np.full((len(ids), 4), np.nan)
        dev_speech = np.full_like(dev_text, np.nan)
        for session in "12345":
            if session == fold:
                continue
            idx, t, a = predictions[tuple(sorted((fold, session)))]
            mask = parts[idx] == session
            dev_text[idx[mask]] = t[mask]
            dev_speech[idx[mask]] = a[mask]
        dev = parts != fold
        save(f"fold{fold}_dev", dev, dev_text[dev], dev_speech[dev])


def train(dataset, cfg, device, scores):
    items = read_manifest(cfg[dataset], dataset)
    tokenizer = RobertaTokenizer.from_pretrained(cfg["roberta"], local_files_only=True)
    packed = pack_text(items, tokenizer, dataset)
    targets = [u for u in items if u.label >= 0]
    ids = np.array([u.name for u in targets])
    parts = np.array([u.split for u in targets])
    labels = np.array([u.label for u in targets])
    expected = set("12345") if dataset == "iemocap" else {"train", "dev", "test"}
    if set(parts) != expected:
        raise ValueError(f"Incomplete {dataset} manifest")
    tokens = [torch.stack(v).long().to(device) for v in zip(*(packed[k] for k in ids))]
    y = torch.as_tensor(labels, device=device)
    features = speech_features(cfg["wavlm"], targets, device)
    n_classes = len(CLASSES[dataset])
    seed = cfg["seed"]
    predictions = {}
    small = cfg.get("iemocap_microbatch_8", {}).get(str(seed), [])
    for key in splits(dataset):
        print(dataset, "split:", *key, flush=True)
        eval_mask = np.isin(parts, key)
        tr, ev = np.flatnonzero(~eval_mask), np.flatnonzero(eval_mask)
        text_train = tr[np.argsort(ids[tr])]
        text_test = ev[np.argsort(ids[ev])]
        micro = 8 if "".join(key) in small else 16
        text = train_text(cfg["roberta"], tokens, y, text_train, text_test, seed, n_classes, micro)
        speech = train_speech(features, y, tr, ev, seed, n_classes)
        predictions[key] = ev, text[np.argsort(text_test)], speech
    export(dataset, scores, ids, parts, labels, predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/train.json"))
    parser.add_argument("--dataset", choices=["meld", "iemocap", "both"], default="both")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--scores", type=Path, default=Path("scores"))
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    torch.backends.cuda.matmul.allow_tf32 = True
    for dataset in ["meld", "iemocap"] if args.dataset == "both" else [args.dataset]:
        train(dataset, cfg, torch.device(args.device), args.scores)
