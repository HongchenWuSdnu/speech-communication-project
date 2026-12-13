from __future__ import annotations

from dataclasses import asdict, dataclass
import json

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import Wav2Vec2Model


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, alpha):
        ctx.alpha = float(alpha)
        return values.view_as(values)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.alpha * gradient, None


def grad_reverse(values, alpha):
    return GradientReversal.apply(values, alpha)


@dataclass(frozen=True)
class Experiment:
    name: str
    extra_transformer: bool
    hidden_mask: bool
    sat: bool
    fusion: str = 'gate'


EXPERIMENTS = {
    cfg.name: cfg for cfg in [
        Experiment('A_base', False, False, False),
        Experiment('C_gate', True, True, False),
        Experiment('E_gate_SAT_noCB', True, True, True),
        Experiment('C_gate_noTRF', False, True, False),
        Experiment('C_concat', True, True, False, 'concat'),
        Experiment('E_concat_SAT_noCB', True, True, True, 'concat'),
        Experiment('C_concat_noTRF', False, True, False, 'concat'),
        Experiment('B_trf_only', True, False, False),
    ]
}


class HiddenMask(nn.Module):
    """Time/feature masking of final contextual states, with the old default spans."""
    def __init__(self, time_probability=0.05, time_span=10, feature_probability=0.05, feature_span=64):
        super().__init__()
        self.time_probability, self.time_span = time_probability, time_span
        self.feature_probability, self.feature_span = feature_probability, feature_span

    def forward(self, hidden, lengths):
        if not self.training:
            return hidden
        keep = torch.ones_like(hidden)
        _, _, channels = hidden.shape
        for b, raw_length in enumerate(lengths.tolist()):
            length = int(raw_length)
            if self.time_probability > 0:
                span = min(self.time_span, length)
                count = max(1, int(length * self.time_probability / span))
                for _ in range(count):
                    start = int(torch.randint(length - span + 1, (1,), device=hidden.device).item())
                    keep[b, start:start + span, :] = 0
            if self.feature_probability > 0:
                # Preserve span=64 for the real 768-D encoder; never erase all
                # channels of the deliberately tiny smoke-test encoder.
                span = min(self.feature_span, max(1, channels // 2))
                count = max(1, int(channels * self.feature_probability / span))
                for _ in range(count):
                    start = int(torch.randint(channels - span + 1, (1,), device=hidden.device).item())
                    keep[b, :, start:start + span] = 0
        return hidden * keep


class SERModel(nn.Module):
    def __init__(self, model_dir, experiment, num_speakers, unfreeze_last_n=2, extra_ffn=2048, lstm_hidden=64, lstm_layers=2):
        super().__init__()
        if num_speakers < 2:
            raise ValueError('At least two training speaker identities are needed.')
        self.experiment = experiment
        self.backbone = Wav2Vec2Model.from_pretrained(str(model_dir), local_files_only=True)
        if getattr(self.backbone.config, 'add_adapter', False):
            raise ValueError('This revision supports wav2vec2 without extra convolutional adapters.')
        self.original_internal_specaugment = bool(self.backbone.config.apply_spec_augment)
        # Make A/no-mask controls genuinely free of native SpecAugment.
        self.backbone.config.apply_spec_augment = False
        for p in self.backbone.parameters():
            p.requires_grad = False
        layers = self.backbone.encoder.layers
        if not 0 <= unfreeze_last_n <= len(layers):
            raise ValueError('Invalid number of trainable backbone Transformer layers.')
        if unfreeze_last_n:
            for layer in layers[-unfreeze_last_n:]:
                for p in layer.parameters():
                    p.requires_grad = True
        self.use_backbone_attention_mask = self.backbone.config.feat_extract_norm == 'layer'
        channels = self.backbone.config.hidden_size
        self.mask = HiddenMask() if experiment.hidden_mask else None
        if experiment.extra_transformer:
            heads = 8 if channels % 8 == 0 else 1
            layer = nn.TransformerEncoderLayer(channels, heads, dim_feedforward=extra_ffn, dropout=0.1, activation='gelu', batch_first=True, norm_first=True)
            self.extra = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        else:
            self.extra = None
        self.lstm = nn.LSTM(channels, lstm_hidden, num_layers=lstm_layers, bidirectional=True, batch_first=True, dropout=0.3 if lstm_layers > 1 else 0.0)
        self.deep_projection = nn.Identity() if 2 * lstm_hidden == 128 else nn.Linear(2 * lstm_hidden, 128)
        self.temporal_attention = nn.Sequential(nn.Linear(2 * lstm_hidden, 64), nn.Tanh(), nn.Linear(64, 1))
        self.traditional = nn.Sequential(nn.Linear(45, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2))
        self.gate_trad = nn.Linear(128, 128)
        self.gate_deep = nn.Linear(128, 128)
        fused_dim = 256 if experiment.fusion == 'concat' else 128
        self.emotion_head = nn.Sequential(nn.Linear(fused_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 6))
        self.speaker_head = nn.Sequential(nn.Linear(fused_dim, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, num_speakers))
        self.embedding_dim = fused_dim

    def frame_lengths(self, lengths):
        for kernel, stride in zip(self.backbone.config.conv_kernel, self.backbone.config.conv_stride):
            lengths = torch.div(lengths - kernel, stride, rounding_mode='floor') + 1
        if (lengths < 1).any():
            raise ValueError('Audio too short for this backbone convolutional stack.')
        return lengths

    def forward(self, waveforms, lengths, traditional, alpha=0.0):
        input_mask = torch.arange(waveforms.shape[1], device=waveforms.device)[None, :] < lengths[:, None]
        hidden = self.backbone(waveforms, attention_mask=input_mask.long() if self.use_backbone_attention_mask else None).last_hidden_state
        frame_lengths = self.frame_lengths(lengths)
        frame_mask = torch.arange(hidden.shape[1], device=hidden.device)[None, :] < frame_lengths[:, None]
        if self.mask is not None:
            hidden = self.mask(hidden, frame_lengths)
        if self.extra is not None:
            hidden = self.extra(hidden, src_key_padding_mask=~frame_mask)
        packed = pack_padded_sequence(hidden, frame_lengths.detach().cpu(), batch_first=True, enforce_sorted=False)
        packed_output, _ = self.lstm(packed)
        temporal, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=hidden.shape[1])
        scores = self.temporal_attention(temporal).squeeze(-1).masked_fill(~frame_mask, float('-inf'))
        weights = scores.softmax(dim=1)
        deep = self.deep_projection((temporal * weights.unsqueeze(-1)).sum(dim=1))
        trad = self.traditional(traditional)
        if self.experiment.fusion == 'concat':
            fused = torch.cat([deep, trad], dim=1)
        else:
            gate = torch.sigmoid(self.gate_trad(trad) + self.gate_deep(deep))
            fused = gate * trad + (1 - gate) * deep
        return {
            'emotion_logits': self.emotion_head(fused),
            'speaker_logits': self.speaker_head(grad_reverse(fused, alpha)) if self.experiment.sat else None,
            'h_deep': deep,
            'h_fuse': fused,
            'attention_weights': weights,
        }

    def description(self):
        return {
            'experiment': asdict(self.experiment),
            'backbone': json.loads(self.backbone.config.to_json_string(use_diff=False)),
            'original_backbone_specaugment': self.original_internal_specaugment,
            'effective_backbone_specaugment': False,
            'backbone_attention_mask': self.use_backbone_attention_mask,
            'backbone_mask_policy': 'layer-norm models receive the true mask; group-norm models follow HF no-attention-mask guidance; downstream pooling always excludes padding',
            'trainable_parameters': sum(p.numel() for p in self.parameters() if p.requires_grad),
            'trainable_backbone_parameters': sum(p.numel() for p in self.backbone.parameters() if p.requires_grad),
            'fused_embedding_dim': self.embedding_dim,
        }
