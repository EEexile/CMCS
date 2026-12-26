import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

from cmcs import Weights, predict
from cmcs.calibration import calibrate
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


def run(dataset, scores, params, fraction, output):
    pending = {}
    rows, detection = [], []
    labels_by_id = {}
    labeled = []
    for unit in range(1, 3 if dataset == "meld" else 6):
        stem = f"meld{unit}" if dataset == "meld" else f"fold{unit}"
        key = stem if dataset == "meld" else dataset
        ids, t, a, y = read_scores(scores / f"{stem}_test.npz", dataset)
        pred = predict(t, a, Weights(**params[key]), fraction)
        names = dict(zip(ids, y if y is not None else [None] * len(ids)))
        if dataset == "meld" and unit > 1 and labels_by_id != names:
            raise ValueError("MELD runs must use the same test items and labels")
        if dataset == "iemocap" and not all(i.startswith(f"Ses{unit:02d}") for i in ids):
            raise ValueError(f"{stem} contains another session")
        labels_by_id.update(names)
        labeled.append(y is not None)
        pending[stem] = dict(ids=ids, **vars(pred))
        if y is not None:
            rows.extend(dict(unit=unit, **r) for r in evaluate(y, pred, t.shape[1]))
            detection.extend(dict(unit=unit, **r) for r in screening(y, pred))

    if any(labeled) and not all(labeled):
        raise ValueError("Provide labels for every file or omit them for inference")
    summary_path = output / f"{dataset}_classification.csv"
    detection_path = output / f"{dataset}_detection.csv"
    if not rows and (summary_path.exists() or detection_path.exists()):
        raise FileExistsError("Use a separate output directory for unlabeled predictions")
    output.mkdir(parents=True, exist_ok=True)
    for stem, values in pending.items():
        np.savez_compressed(output / f"{stem}.npz", **values)
    if rows:
        write_csv(summary_path, rows)
        write_csv(detection_path, detection)
        summarize(dataset, rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate selective speech-text fusion.")
    parser.add_argument("--dataset", choices=["meld", "iemocap", "both"], default="both")
    parser.add_argument("--scores", type=Path, default=Path("scores"))
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--weights", type=Path, default=Path("configs/weights.json"))
    calibration.add_argument("--fit", action="store_true", help="Fit weights on MELD development scores")
    parser.add_argument("--fraction", type=float, default=0.2)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.fit:
        weights = calibrate(args.scores)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "weights.json").write_text(json.dumps(weights, indent=2) + "\n", encoding="utf-8")
    else:
        weights = json.loads(args.weights.read_text(encoding="utf-8"))
    for ds in ["meld", "iemocap"] if args.dataset == "both" else [args.dataset]:
        run(ds, args.scores, weights, args.fraction, args.out)
