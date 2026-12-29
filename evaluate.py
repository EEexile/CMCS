import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np

from cmcs import CMCS
from cmcs.data import read_scores
from cmcs.metrics import evaluate, screening


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(dataset, rows):
    metric = "Accuracy" if dataset == "meld" else "WA"
    print(f"\n{dataset.upper():<16} {metric:>9} {'UA':>8} {'W-F1':>8}")
    for name in dict.fromkeys(row["method"] for row in rows):
        group = [r for r in rows if r["method"] == name]
        values = [mean(row[k] for row in group) for k in ("accuracy", "ua", "wf1")]
        print(f"{name:<16} {values[0]:9.2f} {values[1]:8.2f} {values[2]:8.2f}")


def run(dataset, scores, fraction, output):
    names = ["meld"] if dataset == "meld" else [f"fold{i}" for i in range(1, 6)]
    rows, detection = [], []
    output.mkdir(parents=True, exist_ok=True)
    for unit, name in enumerate(names, 1):
        dev, t, a, y_dev = read_scores(scores / f"{name}_dev.npz", dataset)
        ids, text, speech, y = read_scores(scores / f"{name}_test.npz", dataset)
        if not set(dev).isdisjoint(ids):
            raise ValueError(f"{name}: overlapping development and test data")
        if dataset == "iemocap":
            sessions = {f"Ses{i:02d}" for i in range(1, 6)}
            test_session = f"Ses{unit:02d}"
            if {k[:5] for k in ids} != {test_session} or {k[:5] for k in dev} != sessions - {
                test_session
            }:
                raise ValueError(f"{name}: invalid session split")
        model = CMCS.fit(t, a, y_dev)
        pred = model.predict(text, speech, fraction)
        np.savez_compressed(output / f"{name}.npz", ids=ids, **vars(pred))
        rows.extend(dict(unit=unit, **r) for r in evaluate(y, pred, text.shape[1]))
        detection.extend(dict(unit=unit, **r) for r in screening(y, pred))

    write_csv(output / f"{dataset}_classification.csv", rows)
    write_csv(output / f"{dataset}_detection.csv", detection)
    summarize(dataset, rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["meld", "iemocap", "both"], default="both")
    parser.add_argument("--scores", type=Path, default=Path("scores"))
    parser.add_argument("--fraction", type=float, default=0.2)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    for ds in ["meld", "iemocap"] if args.dataset == "both" else [args.dataset]:
        run(ds, args.scores, args.fraction, args.out)
