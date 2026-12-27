from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import log_softmax
from torch.nn import functional as F

from .corpus import audio_batch, meld_role
from .metrics import classification
from .models import SourceSpeechModel, SpeechModel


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
    device: str = "cpu"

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


def forward(model, batch, packed=None):
    device = next(model.parameters()).device
    if packed is not None:
        fields = zip(*(packed[u.name] for u in batch))
        ids, mask, target = (torch.stack(values) for values in fields)
        width = int(mask.sum(1).max()) if model.trim_padding else ids.size(1)
        return model(*(x[:, :width].to(device) for x in (ids, mask, target)))

    source = isinstance(model, SourceSpeechModel)
    audio, lengths = audio_batch(batch, dynamic=source)
    bf16 = source and device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        return model(audio.to(device), lengths.to(device))


@torch.no_grad()
def infer(model, rows, size, packed=None):
    model.eval()
    scores = [forward(model, batch, packed).float().cpu() for batch in batches(rows, size)]
    return torch.cat(scores).numpy()


def fit(cfg, tag, model, data, *, packed=None, anchor=None, run=1, residual=False):
    model.to(cfg.device)
    train, valid = data["train"], data.get("dev")
    metric = "wf1" if "dev" in data else "accuracy"
    if valid is None and cfg.iemocap_selection == "heldout_wa":
        valid = data["test"]

    source = isinstance(model, SourceSpeechModel)
    seed = 42
    if packed is not None:
        if "dev" in data:
            valid = [u for u in train if meld_role(u.dialogue) == "C"]
            train = [u for u in train if meld_role(u.dialogue) == "A"]
            if not train or not valid:
                raise ValueError("Empty MELD text partition")
        optimizer = adamw(model.parameters(), 1e-5)
    elif source:
        optimizer = adamw([p for p in model.parameters() if p.requires_grad], 5e-5)
    else:
        seed = 82 + run
        optimizer = adamw(
            [
                {"params": model.reader.parameters(), "lr": 1e-3},
                {"params": model.block.parameters(), "lr": 1e-5},
            ]
        )

    rng = torch.Generator().manual_seed(seed)
    path = Path(cfg.checkpoints) / f"{tag}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    best = -np.inf
    for epoch in range(1, cfg.epochs + 1):
        # The target speech branch is fine-tuned with dropout disabled.
        model.train(not isinstance(model, SpeechModel))
        if source:
            rng.manual_seed(10042 + epoch)
            loader = torch.utils.data.DataLoader(
                train, cfg.batch_size, shuffle=True, generator=rng, collate_fn=list
            )
        else:
            loader = batches(train, cfg.batch_size, rng)

        total = 0.0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = forward(model, batch, packed).float()
            if residual:
                logits += torch.as_tensor(matrix(anchor, batch), device=cfg.device)
            loss = F.cross_entropy(logits, torch.as_tensor(labels(batch), device=cfg.device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{tag}: non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True, foreach=False)
            optimizer.step()
            total += loss.item() * len(batch)

        report = f"{tag} epoch={epoch} loss={total / len(train):.5f}"
        save = epoch == cfg.epochs
        if valid:
            z = infer(model, valid, cfg.batch_size, packed)
            if anchor is not None:
                z += matrix(anchor, valid)
            score = classification(labels(valid), z.argmax(1), z.shape[1])[metric]
            scheduler.step(score)
            save = score > best
            best = max(best, score)
            report += f" score={score:.4f}"
        print(report, flush=True)
        if save:
            torch.save({"epoch": epoch, "model": model.state_dict()}, path)

    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return model.eval()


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
        objective, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B", options={"ftol": 1e-13, "gtol": 1e-9}
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return (fit.x - fit.x.mean()).astype(np.float32)


def pairwise_offset(cfg, scores, data):
    """Fit MELD class offsets from pairwise margins."""
    train, dev = data["train"], data["dev"]
    classes = len(scores[train[0].name])
    a, b = torch.triu_indices(classes, classes, offset=1, device=cfg.device)
    incidence = (F.one_hot(a, classes) - F.one_hot(b, classes)).float()
    margin = torch.nn.Parameter(torch.zeros(len(a), device=cfg.device))
    optimizer = adamw([margin])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    rng = torch.Generator().manual_seed(47)
    best = -np.inf
    for epoch in range(1, cfg.epochs + 1):
        total = 0.0
        for batch in batches(train, cfg.batch_size, rng):
            z = torch.as_tensor(matrix(scores, batch), device=cfg.device)
            y = torch.as_tensor(labels(batch), device=cfg.device)[:, None]
            diff = z[:, a] - z[:, b] + margin
            active = (y == a) | (y == b)
            loss = F.softplus(torch.where(y == a, -diff, diff).double())[active].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([margin], 1.0, error_if_nonfinite=True, foreach=False)
            optimizer.step()
            total += loss.item() * len(batch)

        offset = (margin.detach() @ incidence / classes).cpu().numpy()
        pred = (matrix(scores, dev) + offset).argmax(1)
        score = classification(labels(dev), pred, classes)["wf1"]
        scheduler.step(score)
        print(f"meld_margins epoch={epoch} loss={total / len(train):.5f} score={score:.4f}", flush=True)
        if score > best:
            best, best_offset = score, offset
            torch.save(
                {"epoch": epoch, "model": {"0": margin.detach()}}, Path(cfg.checkpoints) / "meld_margins.pt"
            )
    return best_offset
