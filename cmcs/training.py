import numpy as np
import torch
from torch.nn.functional import cross_entropy

from .models import SpeechHead, TextModel


def train_text(path, tokens, y, train, test, seed, classes, micro):
    torch.manual_seed(seed)
    model = TextModel(path, classes).to(y.device)
    cuda = y.is_cuda
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01, fused=cuda)
    generator = torch.Generator().manual_seed(seed)
    lengths = tokens[1].sum(1).cpu().numpy()

    def forward(idx):
        width = int((lengths[idx].max() + 7) // 8 * 8)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cuda):
            return model(*(x[idx, :width] for x in tokens)).float()

    outputs = []
    for epoch in range(1, 6):
        model.train()
        order = train[torch.randperm(len(train), generator=generator).numpy()]
        for start in range(0, len(order), 16):
            batch = order[start : start + 16]
            optimizer.zero_grad(set_to_none=True)
            for j in range(0, len(batch), micro):
                idx = batch[j : j + micro]
                loss = cross_entropy(forward(idx), y[idx], reduction="sum") / len(batch)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
            )
            optimizer.step()
        if epoch >= 3:
            model.eval()
            with torch.no_grad():
                outputs.append(
                    torch.cat([forward(test[j : j + 16]) for j in range(0, len(test), 16)])
                    .cpu()
                    .numpy()
                )
    return np.mean(outputs, axis=0)


def train_speech(features, y, train, test, seed, classes):
    ref = features[train]
    mean = ref.mean(0, dtype=np.float64).astype(np.float32)
    std = ref.std(0, dtype=np.float64).astype(np.float32)
    x = np.clip((features - mean) / np.maximum(std, 1e-5), -6.0, 6.0)
    x = torch.as_tensor(x, device=y.device)
    train = torch.as_tensor(train, device=y.device)
    test = torch.as_tensor(test, device=y.device)
    torch.manual_seed(seed)
    model = SpeechHead(x.shape[-1], classes).to(y.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05, fused=y.is_cuda)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 20)
    generator = torch.Generator().manual_seed(seed)
    outputs = []
    for epoch in range(1, 21):
        model.train()
        order = train[torch.randperm(len(train), generator=generator).to(y.device)]
        for idx in order.split(128):
            optimizer.zero_grad(set_to_none=True)
            cross_entropy(model(x[idx]), y[idx]).backward()
            optimizer.step()
        schedule.step()
        if epoch >= 16:
            model.eval()
            with torch.no_grad():
                outputs.append(torch.cat([model(x[idx]) for idx in test.split(256)]))
    return torch.stack(outputs).mean(0).cpu().numpy()
