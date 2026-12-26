import csv
import hashlib
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.nn.utils.rnn import pad_sequence

from .data import CLASSES


@dataclass(frozen=True)
class Utterance:
    name: str
    split: str
    dialogue: str
    group: tuple
    speaker: str
    text: str
    label: int
    start: float
    end: float
    wav: Path
    context_text: str


def seconds(value):
    if not value:
        return math.nan
    result = 0.0
    for part in value.replace(",", ".").split(":"):
        result = 60 * result + float(part)
    return result


def read_manifest(path, dataset):
    path = Path(path)
    items, seen = [], set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["file"].strip()
            if not name or name in seen:
                raise ValueError(f"Missing or duplicate ID: {name}")
            seen.add(name)
            emotion = row["emotion"].strip().lower()
            if dataset == "meld":
                match = re.fullmatch(r"meld_(train|dev|test)_dia(\d+)_utt\d+", name)
                if not match:
                    raise ValueError(f"Invalid MELD ID: {name}")
                split, dialogue = match.groups()
            else:
                match = re.fullmatch(r"Ses0([1-5])[FM]_.+_[FM](?:XX)?\d+(?:@\d+)?", name)
                if not match:
                    raise ValueError(f"Invalid IEMOCAP ID: {name}")
                split, dialogue = match[1], name.rsplit("_", 1)[0]
                if emotion == "exc":
                    emotion = "hap"
            label = CLASSES[dataset].index(emotion) if emotion else -1
            group = (split, dialogue, row.get("season"), row.get("episode"))
            audio = row.get("audio_path") or f"wav/{name}.wav"
            items.append(
                Utterance(
                    name,
                    split,
                    dialogue,
                    group,
                    row["speaker"],
                    row["text"],
                    label,
                    seconds(row["start"]),
                    seconds(row["end"]),
                    path.parent / audio,
                    row.get("context_text") or row["text"],
                )
            )
    return items


def partition(items, dataset, fold=1):
    targets = [u for u in items if u.label != -1]
    if dataset == "meld":
        return {
            split: [u for u in targets if u.split == split] for split in ("train", "dev", "test")
        }
    return {
        "train": [u for u in targets if u.split != str(fold)],
        "test": [u for u in targets if u.split == str(fold)],
    }


def meld_role(dialogue):
    key = f"42|train|{dialogue}".encode()
    bucket = int(hashlib.sha256(key).hexdigest(), 16) % 100
    return "A" if bucket < 70 else "B" if bucket < 90 else "C"


def pack_text(items, tokenizer, dataset, length=128):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    marker = encode("[Current] <SELF>")
    same, other = encode("<SELF>"), encode("<OTHER>")
    eos, pad = tokenizer.eos_token_id, tokenizer.pad_token_id
    content = {u.name: encode(u.text) for u in items}
    context = {
        u.name: encode(u.context_text) if u.context_text != u.text else content[u.name]
        for u in items
    }
    history = defaultdict(list)
    for u in items:
        if 0 <= u.start < u.end and math.isfinite(u.end):
            history[u.group].append(u)
    for group in history.values():
        group.sort(key=lambda u: (u.end, u.start, u.name))

    packed = {}
    for u in items:
        if u.label < 0:
            continue
        current = (marker + content[u.name])[: length - 2]
        tokens = current
        if 0 <= u.start < u.end and math.isfinite(u.end):
            for prev in reversed(history[u.group]):
                if prev.end > u.start:
                    continue
                role = same if prev.speaker == u.speaker else other
                segment = role + context[prev.name] + [eos, eos]
                if len(segment) + len(tokens) > length - 2:
                    break
                tokens = segment + tokens
        start = 1 + len(tokens) - len(current)
        if dataset == "meld":
            start += len(marker)
        if start >= 1 + len(tokens):
            raise ValueError(f"Empty target span: {u.name}")
        ids = [tokenizer.bos_token_id] + tokens + [eos]
        target = torch.zeros(length, dtype=torch.bool)
        target[start : len(ids) - 1] = True
        packed[u.name] = (
            torch.tensor(ids + [pad] * (length - len(ids))),
            torch.arange(length) < len(ids),
            target,
        )
    return packed


def audio_batch(items, dynamic=False, max_samples=160000):
    waves = []
    for u in items:
        wav, sr = sf.read(u.wav, dtype="float32", always_2d=True, frames=-1)
        x = torch.from_numpy(wav).mean(1)
        if sr != 16000:
            from torchaudio.functional import resample

            x = resample(x, sr, 16000)
        x = x[:max_samples]
        if len(x) < 400 or not np.isfinite(x.numpy()).all():
            raise ValueError(f"Invalid audio: {u.name}")
        waves.append(x)

    lengths = torch.tensor([len(x) for x in waves])
    audio = pad_sequence(waves, batch_first=True)
    if not dynamic:
        audio = torch.nn.functional.pad(audio, (0, max_samples - audio.size(1)))
    return audio, lengths
