import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import RobertaModel, Wav2Vec2Model


class TextModel(nn.Module):
    def __init__(self, path, classes):
        super().__init__()
        self.encoder = RobertaModel.from_pretrained(
            path,
            local_files_only=True,
            add_pooling_layer=False,
        )
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, classes)

    def forward(self, ids, mask, target):
        states = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        weights = target.unsqueeze(-1).to(states.dtype)
        pooled = (states * weights).sum(1) / weights.sum(1).clamp_min(1)
        return self.classifier(self.dropout(pooled))


class SpeechHead(nn.Module):
    def __init__(self, hidden, classes, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
            self.query = nn.Parameter(torch.randn(1, 2, 96) * 0.02)
            self.Q = nn.Linear(96, 96)
            self.K = nn.Linear(hidden, 96)
            self.V = nn.Linear(hidden, 96)
            self.O = nn.Linear(96, 96)
            self.norm1 = nn.LayerNorm(96)
            self.ff1 = nn.Linear(96, 384)
            self.ff2 = nn.Linear(384, 96)
            self.norm2 = nn.LayerNorm(96)
            self.output = nn.Linear(96, classes, bias=False)
            nn.init.zeros_(self.output.weight)

    def forward(self, frames, valid):
        batch = len(frames)

        def heads(x):
            return x.reshape(batch, -1, 4, 24).transpose(1, 2)

        query = self.query.expand(batch, -1, -1)
        frames = frames.masked_fill(~valid.unsqueeze(-1), 0)
        scores = heads(self.Q(query)) @ heads(self.K(frames)).transpose(-2, -1)
        scores = scores.masked_fill(~valid[:, None, None, :], -torch.inf)
        attention = (scores / math.sqrt(24)).softmax(-1)
        pooled = (attention @ heads(self.V(frames))).transpose(1, 2).reshape(batch, 2, 96)
        x = self.norm1(query + self.O(pooled))
        x = self.norm2(x + self.ff2(F.gelu(self.ff1(x))))
        scores = self.output(x.mean(1))
        return scores - scores.mean(-1, keepdim=True)


def speech_encoder(path):
    return Wav2Vec2Model.from_pretrained(
        path,
        local_files_only=True,
        apply_spec_augment=False,
        layerdrop=0.0,
        attn_implementation="eager",
    )


def encode_audio(encoder, samples, lengths):
    mask = torch.arange(samples.size(1), device=lengths.device) < lengths[:, None]
    h = encoder(samples, attention_mask=mask.long()).last_hidden_state
    n = encoder._get_feat_extract_output_lengths(lengths)
    if (n < 1).any():
        raise ValueError("No valid speech frames")
    return h, torch.arange(h.size(1), device=h.device) < n[:, None]


class SpeechModel(nn.Module):
    def __init__(self, path, classes, seed, source_block=None):
        super().__init__()
        self.encoder = speech_encoder(path)
        self.encoder.requires_grad_(False)
        if source_block is not None:
            self.block.load_state_dict(source_block)
        self.block.requires_grad_(True)
        self.reader = SpeechHead(self.encoder.config.hidden_size, classes, seed)
        self.eval()

    @property
    def block(self):
        return self.encoder.encoder.layers[-1]

    def forward(self, samples, lengths):
        frames, valid = encode_audio(self.encoder, samples, lengths)
        return self.reader(frames, valid)


class SourceSpeechModel(nn.Module):
    """IEMOCAP speech pretraining for transfer to MELD."""

    def __init__(self, path):
        super().__init__()
        self.encoder = speech_encoder(path)
        self.encoder.feature_extractor.requires_grad_(False)
        if hasattr(self.encoder, "masked_spec_embed"):
            self.encoder.masked_spec_embed.requires_grad_(False)
        width = self.encoder.config.hidden_size
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(42).get_state())
            self.attention = nn.Sequential(
                nn.Linear(width, 256),
                nn.Tanh(),
                nn.Dropout(0.1),
                nn.Linear(256, 1),
            )
            self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(width, 4))

    def forward(self, samples, lengths):
        states, valid = encode_audio(self.encoder, samples, lengths)
        scores = self.attention(states).masked_fill(~valid.unsqueeze(-1), -1e9)
        pooled = (scores.softmax(1) * states).sum(1)
        return self.classifier(pooled)
