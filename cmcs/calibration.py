from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from .data import check_labels, check_scores, read_scores


@dataclass(frozen=True)
class Weights:
    inverse_temperature: float
    text: float
    speech: float

    def __post_init__(self):
        values = (self.inverse_temperature, self.text, self.speech)
        if not np.isfinite(values).all() or min(values[:2]) <= 0 or self.speech < 0:
            raise ValueError("Invalid calibration weights")


def fit_weights(text, speech, labels):
    """Fit text temperature and cross-modal weights on development logits."""
    t, a = check_scores(text, speech)
    y = check_labels(labels, t.shape)
    rows = np.arange(len(y))

    def fit(*scores):
        terms = np.stack(scores).astype(np.float64)

        def loss(w):
            logits = np.einsum("m,mnc->nc", w, terms)
            lp = log_softmax(logits, axis=1)
            residual = np.exp(lp)
            residual[rows, y] -= 1
            grad = np.einsum("nc,mnc->m", residual, terms) / len(y)
            return -lp[rows, y].mean(), grad

        result = minimize(
            loss,
            [1.0, 0.0][: len(scores)],
            jac=True,
            method="L-BFGS-B",
            bounds=[(1e-6, None), (0.0, None)][: len(scores)],
            options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 300},
        )
        if not result.success:
            raise RuntimeError(result.message)
        return result.x

    return Weights(*fit(t), *fit(t, a))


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
            raise ValueError("MELD runs must have matching development data")
        reference = labels
        params = asdict(fit_weights(t, a, y))
        if run.startswith("generic"):
            generic.append(params)
        else:
            result[run] = params

    # IEMOCAP uses the mean of the two generic MELD development fits.
    result["iemocap"] = {key: (generic[0][key] + generic[1][key]) / 2 for key in generic[0]}
    return result
