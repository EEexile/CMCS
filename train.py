import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from transformers import RobertaTokenizer

from cmcs.corpus import pack_text, partition, read_manifest
from cmcs.data import CLASSES, write_scores
from cmcs.models import SourceSpeechModel, SpeechModel, TextModel
from cmcs.training import Settings, fit, fit_bias, infer, labels, matrix, pairwise_offset


def fit_text(cfg, tag, data, packed):
    torch.manual_seed(42)
    dataset = "meld" if "dev" in data else "iemocap"
    model = TextModel(cfg.roberta, len(CLASSES[dataset]), trim_padding=dataset == "iemocap")
    fit(cfg, tag + "_text", model, data, packed=packed)

    rows = [u for split in data.values() for u in split]
    logits = infer(model, rows, cfg.batch_size, packed)
    raw = {u.name: z for u, z in zip(rows, logits)}
    bias = fit_bias(matrix(raw, data["train"]), labels(data["train"]))
    scores = {key: z + bias for key, z in raw.items()}
    offset = pairwise_offset(cfg, scores, data) if dataset == "meld" else np.zeros_like(bias)
    np.savez(Path(cfg.checkpoints) / f"{tag}_adjustment.npz", bias=bias, offset=offset)
    return scores, offset


def fit_speech(cfg, tag, data, text, splits, *, run=1, source=None, block=None, residual=False):
    torch.manual_seed(80 + run)
    anchor, offset = text
    model = SpeechModel(source or cfg.wav2vec, len(offset), 42060 + run, source_block=block)
    fit(cfg, tag + "_speech", model, data, anchor=anchor, run=run, residual=residual)

    for split in splits:
        rows = data[split]
        path = Path(cfg.scores) / f"{tag}_{split}.npz"
        audio = infer(model, rows, cfg.batch_size)
        write_scores(path, [u.name for u in rows], matrix(anchor, rows) + offset, audio, labels(rows))
    if residual:
        return model.block.cpu().state_dict()


def train(cfg):
    tokenizer = RobertaTokenizer.from_pretrained(cfg.tokenizer or cfg.roberta, local_files_only=True)
    meld = read_manifest(cfg.meld, "meld")
    iem = read_manifest(cfg.iemocap, "iemocap")

    # MELD: train text once and compare two speech initializations.
    data = partition(meld, "meld")
    text = fit_text(cfg, "meld", data, pack_text(meld, tokenizer, "meld"))
    torch.manual_seed(42)
    source = fit(cfg, "iemocap_source", SourceSpeechModel(cfg.wav2vec), partition(iem, "iemocap", 1))
    encoder = Path(cfg.checkpoints) / "speech_encoder"
    source.encoder.save_pretrained(encoder)
    del source
    for run in (1, 2):
        fit_speech(cfg, f"meld{run}", data, text, ("dev", "test"), run=run, source=encoder)
        fit_speech(cfg, f"generic{run}", data, text, ("dev",), run=run)

    # IEMOCAP: transfer the last speech encoder block, then fit each fold.
    block = fit_speech(cfg, "meld_source", data, text, (), residual=True)
    packed = pack_text(iem, tokenizer, "iemocap")
    for fold in range(1, 6):
        data = partition(iem, "iemocap", fold)
        tag = f"fold{fold}"
        text = fit_text(cfg, tag, data, packed)
        fit_speech(cfg, tag, data, text, ("test",), block=block)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the MELD and IEMOCAP models.")
    parser.add_argument("--config", type=Path, default=Path("configs/train.json"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    settings = Settings(device=args.device, **json.loads(args.config.read_text(encoding="utf-8")))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    train(settings)
