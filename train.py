import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import RobertaTokenizer

from cmcs.corpus import audio_batch, meld_role, pack_text, partition, read_manifest
from cmcs.data import CLASSES, write_scores
from cmcs.models import SourceSpeechModel, SpeechModel, TextModel
from cmcs.training import (
    Settings,
    adamw,
    fit_bias,
    infer,
    labels,
    matrix,
    pairwise_offset,
    train_classifier,
)


def validation(cfg, data):
    if "dev" in data:
        return data["dev"], "wf1"
    return (data["test"] if cfg.iemocap_selection == "heldout_wa" else None), "accuracy"


def fit_text(cfg, dataset, tag, data, packed, device):
    torch.manual_seed(42)
    model = TextModel(cfg.roberta, len(CLASSES[dataset])).to(device)
    train = data["train"]
    valid, metric = validation(cfg, data)
    if dataset == "meld":
        valid = [u for u in train if meld_role(u.dialogue) == "C"]
        train = [u for u in train if meld_role(u.dialogue) == "A"]
        if not train or not valid:
            raise ValueError("Empty MELD text partition")

    def forward(batch):
        fields = zip(*(packed[u.name] for u in batch))
        ids, mask, target = (torch.stack(values) for values in fields)
        width = int(mask.sum(1).max()) if dataset == "iemocap" else ids.shape[1]
        return model(*(x[:, :width].to(device) for x in (ids, mask, target)))

    train_classifier(
        cfg, tag + "_text", model, forward, adamw(model.parameters(), 1e-5), train, valid, metric
    )
    items = [item for split in data.values() for item in split]
    logits = infer(model, forward, items, cfg.batch_size)
    train = data["train"]
    raw = {u.name: z for u, z in zip(items, logits)}
    bias = fit_bias(matrix(raw, train), labels(train))
    scores = {key: z + bias for key, z in raw.items()}
    offset = np.zeros_like(bias)
    if dataset == "meld":
        offset = pairwise_offset(cfg, scores, train, data["dev"], device)
    np.savez(Path(cfg.checkpoints) / f"{tag}_adjustment.npz", bias=bias, offset=offset)
    return scores, offset


def source_speech(cfg, items, device):
    torch.manual_seed(42)
    data = partition(items, "iemocap", fold=1)
    model = SourceSpeechModel(cfg.wav2vec).to(device)
    valid, metric = validation(cfg, data)

    def forward(batch):
        x, lengths = audio_batch(batch, dynamic=True)
        with torch.autocast(
            device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda" and torch.cuda.is_bf16_supported(),
        ):
            return model(x.to(device), lengths.to(device))

    def sampler(epoch):
        rng = torch.Generator().manual_seed(42 + 10000 + epoch)
        return torch.utils.data.DataLoader(
            data["train"], cfg.batch_size, shuffle=True, generator=rng, collate_fn=list
        )

    optimizer = adamw([p for p in model.parameters() if p.requires_grad], 5e-5)
    train_classifier(
        cfg,
        "iemocap_source",
        model,
        forward,
        optimizer,
        data["train"],
        valid,
        metric,
        sampler=sampler,
    )
    path = Path(cfg.checkpoints) / "speech_encoder"
    model.encoder.save_pretrained(path)
    return path


def fit_speech(
    cfg,
    dataset,
    tag,
    data,
    text,
    device,
    *,
    run=1,
    source=None,
    block=None,
    residual=False,
    splits=("test",),
):
    torch.manual_seed(80 + run)
    anchor, offset = text
    model = SpeechModel(
        source or cfg.wav2vec, len(CLASSES[dataset]), 42060 + run, source_block=block
    ).to(device)
    optimizer = adamw(
        [
            {"params": model.reader.parameters(), "lr": 1e-3},
            {"params": model.block.parameters(), "lr": 1e-5},
        ]
    )

    def forward(batch):
        x, lengths = audio_batch(batch)
        return model(x.to(device), lengths.to(device))

    valid, metric = validation(cfg, data)
    train_classifier(
        cfg,
        tag + "_speech",
        model,
        forward,
        optimizer,
        data["train"],
        valid,
        metric,
        seed=82 + run,
        anchor=anchor,
        residual=residual,
        dropout=False,
    )
    for split in splits:
        rows = data[split]
        audio = infer(model, forward, rows, cfg.batch_size)
        write_scores(
            Path(cfg.scores) / f"{tag}_{split}.npz",
            [u.name for u in rows],
            matrix(anchor, rows) + offset,
            audio,
            labels(rows),
        )
    if residual:
        return model.block.cpu().state_dict()


def train(cfg, device):
    tokenizer = RobertaTokenizer.from_pretrained(
        cfg.tokenizer or cfg.roberta, local_files_only=True
    )
    meld = read_manifest(cfg.meld, "meld")
    iem = read_manifest(cfg.iemocap, "iemocap")
    data = partition(meld, "meld")
    text = fit_text(cfg, "meld", "meld", data, pack_text(meld, tokenizer, "meld"), device)
    source = source_speech(cfg, iem, device)
    for run in (1, 2):
        fit_speech(
            cfg,
            "meld",
            f"meld{run}",
            data,
            text,
            device,
            run=run,
            source=source,
            splits=("dev", "test"),
        )
        fit_speech(cfg, "meld", f"generic{run}", data, text, device, run=run, splits=("dev",))

    # Transfer only the last encoder block to the four-class task.
    block = fit_speech(cfg, "meld", "meld_source", data, text, device, residual=True, splits=())
    packed = pack_text(iem, tokenizer, "iemocap")
    for fold in range(1, 6):
        data = partition(iem, "iemocap", fold)
        tag = f"fold{fold}"
        text = fit_text(cfg, "iemocap", tag, data, packed, device)
        fit_speech(cfg, "iemocap", tag, data, text, device, block=block)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the MELD and IEMOCAP models.")
    parser.add_argument("--config", type=Path, default=Path("configs/train.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    settings = Settings(**json.loads(args.config.read_text(encoding="utf-8")))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    train(settings, torch.device(args.device))
