import numpy as np
import soundfile as sf
import torch
from torch import nn
from transformers import RobertaModel, WavLMModel

from .corpus import audio_batch


class TextModel(nn.Module):
    def __init__(self, path, classes):
        super().__init__()
        self.encoder = RobertaModel.from_pretrained(
            path, local_files_only=True, add_pooling_layer=False
        )
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, classes)

    def forward(self, ids, mask, target):
        states = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        weights = target.unsqueeze(-1).to(states.dtype)
        pooled = (states * weights).sum(1) / weights.sum(1).clamp_min(1)
        return self.classifier(self.dropout(pooled))


class SpeechHead(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(6))
        self.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(width, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(256, classes),
        )

    def forward(self, x):
        return self.fc((x * self.alpha.softmax(0)[None, :, None]).sum(1))


@torch.inference_mode()
def speech_features(path, items, device):
    model = WavLMModel.from_pretrained(path, local_files_only=True, apply_spec_augment=False)
    model.eval().requires_grad_(False).to(device)
    if model.config.num_hidden_layers != 24:
        raise ValueError("Expected WavLM-large with 24 layers")
    order = np.argsort([sf.info(u.wav).duration for u in items], kind="stable")
    features = np.empty((len(items), 6, 2 * model.config.hidden_size), dtype=np.float32)
    for start in range(0, len(order), 16):
        idx = order[start : start + 16]
        audio, lengths = audio_batch([items[i] for i in idx])
        mask = torch.arange(audio.size(1))[None, :] < lengths[:, None]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            states = model(
                audio.to(device), attention_mask=mask.long().to(device), output_hidden_states=True
            ).hidden_states
        n = model._get_feat_extract_output_lengths(lengths.to(device))
        valid = torch.arange(states[-1].size(1), device=device)[None, :, None] < n[:, None, None]
        for group in range(6):
            start_layer = 1 + 4 * group
            h = sum(x.float() for x in states[start_layer : start_layer + 4]) / 4
            mean = (h * valid).sum(1) / n[:, None]
            std = (((h - mean[:, None]) ** 2 * valid).sum(1) / n[:, None]).sqrt()
            features[idx, group] = torch.cat([mean, std], dim=1).half().cpu().numpy()
        del states
    return features
