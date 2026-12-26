import argparse
import csv
import os
import re
from pathlib import Path

FIELDS = (
    "file",
    "text",
    "speaker",
    "emotion",
    "start",
    "end",
    "audio_path",
    "context_text",
    "season",
    "episode",
)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def meld_history(folder):
    clock = re.compile(r"\d{1,2}:[0-5]\d:[0-5]\d[.,]\d{1,3}")
    for split in ("train", "dev", "test"):
        for r in rows(folder / f"{split}_sent_emo.csv"):
            name = f"meld_{split}_dia{int(r['Dialogue_ID'])}_utt{int(r['Utterance_ID'])}"
            start, end = r["StartTime"].strip(), r["EndTime"].strip()
            season, episode = r["Season"].strip(), r["Episode"].strip()
            if not (
                clock.fullmatch(start)
                and clock.fullmatch(end)
                and season.isdigit()
                and episode.isdigit()
            ):
                start = end = ""
            yield dict(
                file=name,
                speaker=r["Speaker"],
                text=r["Utterance"],
                start=start,
                end=end,
                season=season,
                episode=episode,
            )


def iemocap_history(folder):
    header = re.compile(r"(Ses0[1-5][FM]_\S+_([FM])(?:XX)?\d+)\s+\[([^\]]*)\]\s*:\s?(.*)")
    for path in sorted(folder.glob("Session*/dialog/transcriptions/Ses*.txt")):
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip().startswith("Ses"):
                continue
            match = header.fullmatch(line.strip())
            if not match:
                raise ValueError(f"Invalid transcript header at {path}:{number}")
            name, role, clock, text = match.groups()
            # Some context-only turns share an XX identifier.
            if "XX" in name.rsplit("_", 1)[1]:
                name += f"@{number}"
            times = re.fullmatch(r"\s*([\d.]+)\s*-\s*([\d.]+)\s*", clock)
            start, end = times.groups() if times else ("", "")
            yield dict(file=name, speaker=name[:5] + role, text=text.strip(), start=start, end=end)


def combine(history, targets):
    source = {}
    for r in history:
        if r["file"] in source:
            raise ValueError(f"Duplicate transcript ID: {r['file']}")
        source[r["file"]] = r
    for target, folder in targets:
        name = target["file"]
        if name not in source:
            raise ValueError(f"Missing transcript or duplicate target: {name}")
        original = source.pop(name)
        text = original["text"] if name.startswith("meld_") else target["text"]
        yield dict(
            original,
            text=text,
            context_text=original["text"],
            emotion=target["emotion"],
            audio_path=f"{folder}/{name}.wav",
        )
    yield from source.values()


def save(folder, history, targets):
    data = list(combine(history, targets))
    if not any(r.get("emotion") for r in data):
        raise ValueError(f"No labeled data in {folder}")
    with (folder / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(data)


def meld_targets(folder, aligned):
    if aligned and not aligned.is_dir():
        raise FileNotFoundError(aligned)
    for split in ("train", "dev", "test"):
        for r in rows(folder / split / f"meld_{split}.csv"):
            # Keep original audio for the two training dialogues with revised IDs.
            original = r["file"].startswith(("meld_train_dia111_", "meld_train_dia446_"))
            if aligned and not original and (aligned / split / (r["file"] + ".wav")).is_file():
                try:
                    directory = os.path.relpath(aligned / split, folder)
                except ValueError:
                    directory = str((aligned / split).resolve())
                yield r, directory
            else:
                yield r, f"{split}/wavs"


def prepare(root, meld, iemocap, aligned=None):
    m, i = root / "meld", root / "iemocap"
    save(m, meld_history(meld), meld_targets(m, aligned))
    save(i, iemocap_history(iemocap), ((r, "wav") for r in rows(i / "all.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add transcription times and dialogue context.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--meld", type=Path, required=True, help="Official MELD CSV directory")
    parser.add_argument("--iemocap", type=Path, required=True, help="IEMOCAP corpus root")
    parser.add_argument("--aligned", type=Path, help="MELD-FAIR WAV directory by split")
    args = parser.parse_args()
    prepare(args.data, args.meld, args.iemocap, args.aligned)
