"""Synthetic fixtures for execution checks only; never research results."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import Wav2Vec2Config, Wav2Vec2Model

from .common import seed_all, write_csv, write_json
from .data import EMOTIONS, MANIFEST_COLUMNS, build_manifest, feature_metadata, save_feature_bundle


def make_fixture(root, speakers=12, utterances_per_emotion=1):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    wav_root, data_root, model_root = root / 'audio', root / 'data', root / 'tiny_random_backbone'
    wav_root.mkdir()
    data_root.mkdir()
    rng = np.random.default_rng(20261125)
    for actor in range(speakers):
        for emotion_index, emotion in enumerate(EMOTIONS):
            for take in range(utterances_per_emotion):
                sample_rate = [16000, 8000, 22050][(actor + emotion_index + take) % 3]
                duration = 0.10 + 0.01 * ((actor + emotion_index) % 3)
                times = np.arange(round(sample_rate * duration)) / sample_rate
                waveform = 0.15 * np.sin(2 * np.pi * (110 + actor * 4 + emotion_index * 10) * times)
                waveform += rng.normal(0, 0.005, len(times))
                if (actor + emotion_index) % 4 == 0:
                    waveform = np.stack([waveform, waveform * 0.8], axis=1)
                name = f'{1001 + actor}_{"DFA" if take == 0 else "IEO"}_{emotion}_XX.wav'
                sf.write(wav_root / name, waveform, sample_rate)
    rows = build_manifest(wav_root)
    values = rng.normal(size=(len(rows), 45)).astype(np.float32)
    # Deliberate fake feature vectors: only exercise alignment and tensor paths.
    metadata = feature_metadata(rows, 16000, 0.12, synthetic=True)
    metadata['implementation'] = 'Deliberately fake seeded random vectors, not extracted acoustic descriptors.'
    save_feature_bundle(data_root / 'features.npz', rows, values, metadata)
    write_csv(data_root / 'manifest.csv', rows, MANIFEST_COLUMNS)
    seed_all(1234)
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, conv_dim=(8, 8, 8), conv_stride=(5, 4, 4), conv_kernel=(10, 3, 3), num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=4, hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0, feat_proj_dropout=0.0, layerdrop=0.0, mask_time_prob=0.05, mask_time_length=2, synthetic_test_only=True)
    Wav2Vec2Model(cfg).save_pretrained(model_root)
    write_json(root / 'SYNTHETIC_TEST_ONLY.json', {'purpose': 'Execution checks only; fake traditional features and random tiny wav2vec2 weights.', 'not_research_results': True})
    return {'root': root, 'wav_root': wav_root, 'manifest': data_root / 'manifest.csv', 'features': data_root / 'features.npz', 'model_dir': model_root}


def training_arguments(fixture, out_dir, experiments=None):
    experiments = experiments or ['A_base', 'C_gate', 'E_gate_SAT_noCB']
    return [
        '--manifest', str(fixture['manifest']), '--features', str(fixture['features']),
        '--wav-root', str(fixture['wav_root']), '--model-dir', str(fixture['model_dir']),
        '--out-dir', str(out_dir), '--seeds', '13', '--experiments', *experiments,
        '--epochs', '3', '--sat-warmup', '1', '--lr-warmup', '1',
        '--batch-size', '8', '--accum-steps', '2', '--workers', '0', '--threads', '1',
        '--max-seconds', '0.12', '--extra-ffn', '64', '--lstm-hidden', '8', '--lstm-layers', '1',
        '--probe-heads', 'linear', 'mlp', '--probe-seeds', '101', '--probe-epochs', '3', '--probe-patience', '0',
        '--device', 'cpu', '--synthetic-test-only',
    ]
