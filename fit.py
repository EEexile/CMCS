import argparse
import json
from dataclasses import asdict
from pathlib import Path

from cmcs import fit_weights
from cmcs.data import read_scores


def calibrate(root):
    result = {}
    generic = []
    reference = None
    for run in ("meld1", "meld2", "generic1", "generic2"):
        ids, t, a, y = read_scores(root / f"{run}_dev.npz", "meld")
        if y is None:
            raise ValueError("Calibration requires development labels")
        labels = dict(zip(ids, y))
        if reference is not None and labels != reference:
            raise ValueError("Development folds must use the same utterances and labels")
        reference = labels
        params = asdict(fit_weights(t, a, y))
        if run.startswith("generic"):
            generic.append(params)
        else:
            result[run] = params

    # IEMOCAP uses the mean of the two generic MELD development fits.
    result["iemocap"] = {key: (generic[0][key] + generic[1][key]) / 2 for key in generic[0]}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate CMCS on MELD development scores.")
    parser.add_argument("--scores", type=Path, default=Path("scores"))
    parser.add_argument("--out", type=Path, default=Path("weights.json"))
    args = parser.parse_args()
    params = calibrate(args.scores)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(params, indent=2) + "\n", encoding="utf-8")
