from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import log_softmax
from torch.nn import functional as F

from .metrics import classification


@dataclass(frozen=True)
class Settings:
    meld: str
    iemocap: str
    roberta: str
    wav2vec: str
    tokenizer: str | None = None
    checkpoints: str = "checkpoints"
    scores: str = "scores"
    batch_size: int = 16
    epochs: int = 60
    iemocap_selection: str = "heldout_wa"

    def __post_init__(self):
        if self.iemocap_selection not in ("heldout_wa", "last_epoch"):
            raise ValueError("Unknown IEMOCAP selection rule")
        if self.batch_size < 1 or self.epochs < 1:
            raise ValueError("Batch size and epochs must be positive")


def adamw(params, lr=1e-3):
    return torch.optim.AdamW(params, lr=lr, weight_decay=0.01, foreach=False, fused=False)


def batches(rows, size, generator=None):
    if generator is not None:
        rows = [rows[i] for i in torch.randperm(len(rows), generator=generator).tolist()]
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def labels(rows):
    return np.array([u.label for u in rows], dtype=np.int64)


def matrix(scores, rows):
    return np.stack([scores[u.name] for u in rows])


@torch.no_grad()
def infer(model, forward, rows, size):
    model.eval()
    return torch.cat([forward(batch).float().cpu() for batch in batches(rows, size)]).numpy()


def optimize(
    settings, tag, model, optimizer, rows, loss_fn, validate, seed, dropout=True, sampler=None
):
    path = Path(settings.checkpoints) / f"{tag}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
        threshold=1e-4,
    )
    rng = torch.Generator().manual_seed(seed)
    best = -np.inf
    for epoch in range(1, settings.epochs + 1):
        model.train(dropout)
        total = 0.0
        loader = sampler(epoch) if sampler else batches(rows, settings.batch_size, rng)
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{tag}: non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True, foreach=False)
            optimizer.step()
            total += loss.item() * len(batch)
        if validate is None:
            save = epoch == settings.epochs
            report = ""
        else:
            with torch.no_grad():
                score = validate()
            schedule.step(score)
            save = score > best
            best = max(best, score)
            report = f" score={score:.4f}"
        print(f"{tag} epoch={epoch} loss={total / len(rows):.5f}{report}", flush=True)
        if save:
            torch.save({"epoch": epoch, "model": model.state_dict()}, path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()


def train_classifier(
    settings,
    tag,
    model,
    forward,
    optimizer,
    train,
    valid,
    metric,
    seed=42,
    anchor=None,
    residual=False,
    dropout=True,
    sampler=None,
):
    def loss_fn(batch):
        logits = forward(batch).float()
        if residual:
            logits = logits + torch.as_tensor(matrix(anchor, batch), device=logits.device)
        target = torch.as_tensor(labels(batch), device=logits.device)
        return F.cross_entropy(logits, target)

    def validate():
        scores = infer(model, forward, valid, settings.batch_size)
        if anchor is not None:
            scores += matrix(anchor, valid)
        return classification(labels(valid), scores.argmax(1), scores.shape[1])[metric]

    optimize(
        settings,
        tag,
        model,
        optimizer,
        train,
        loss_fn,
        validate if valid else None,
        seed,
        dropout,
        sampler,
    )


def fit_bias(scores, y):
    """Fit a zero-sum class bias on training scores."""
    z = scores.astype(np.float64)
    rows = np.arange(len(y))

    def objective(b):
        lp = log_softmax(z + b - b.mean(), axis=1)
        residual = np.exp(lp)
        residual[rows, y] -= 1
        return -lp[rows, y].mean(), residual.mean(axis=0)

    fit = minimize(
        objective,
        np.zeros(z.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-13, "gtol": 1e-9},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return (fit.x - fit.x.mean()).astype(np.float32)


def pairwise_offset(settings, scores, train, dev, device):
    """Project learned pairwise margins onto MELD class scores."""
    classes = len(scores[train[0].name])
    a, b = torch.triu_indices(classes, classes, offset=1, device=device)
    incidence = (F.one_hot(a, classes) - F.one_hot(b, classes)).float()
    margins = torch.nn.ParameterList([torch.nn.Parameter(torch.zeros(len(a), device=device))])

    def loss_fn(batch):
        z = torch.as_tensor(matrix(scores, batch), device=device)
        y = torch.as_tensor(labels(batch), device=device)[:, None]
        active = (y == a) | (y == b)
        diff = z[:, a] - z[:, b] + margins[0]
        loss = F.softplus(torch.where(y == a, -diff, diff).double())
        return loss[active].mean()

    def offset():
        return (margins[0].detach() @ incidence / classes).cpu().numpy()

    def validate():
        pred = (matrix(scores, dev) + offset()).argmax(1)
        return classification(labels(dev), pred, classes)["wf1"]

    optimize(
        settings,
        "meld_margins",
        margins,
        adamw(margins.parameters()),
        train,
        loss_fn,
        validate,
        seed=47,
    )
    return offset()
