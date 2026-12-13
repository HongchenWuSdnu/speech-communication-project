from __future__ import annotations

from pathlib import Path
import math

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler

from .common import seed_worker
from .data import read_audio, normalize_waveform


class AudioDataset(Dataset):
    def __init__(self, rows, features, indices, wav_root, speaker_classes, max_seconds=3.0):
        self.rows = rows
        self.features = features
        self.indices = list(indices)
        self.wav_root = Path(wav_root)
        self.speaker_map = {speaker: i for i, speaker in enumerate(speaker_classes)}
        self.max_seconds = max_seconds

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, local_index):
        index = self.indices[local_index]
        row = self.rows[index]
        audio = read_audio(self.wav_root / row['relative_path'], 16000, self.max_seconds)
        return {
            'waveform': torch.from_numpy(normalize_waveform(audio)),
            'traditional': torch.from_numpy(np.asarray(self.features[index], dtype=np.float32)),
            'emotion': row['emotion_id'],
            'speaker': self.speaker_map.get(row['speaker_id'], -1),
            'index': index,
        }


class AudioCollator:
    def __init__(self, max_seconds=3.0):
        self.target_length = round(16000 * max_seconds)

    def __call__(self, items):
        waveforms = torch.zeros((len(items), self.target_length), dtype=torch.float32)
        lengths = torch.tensor([len(item['waveform']) for item in items], dtype=torch.long)
        for i, item in enumerate(items):
            waveforms[i, :lengths[i]] = item['waveform']
        return {
            'waveforms': waveforms,
            'lengths': lengths,
            'traditional': torch.stack([item['traditional'] for item in items]),
            'emotion': torch.tensor([item['emotion'] for item in items], dtype=torch.long),
            'speaker': torch.tensor([item['speaker'] for item in items], dtype=torch.long),
            'indices': [item['index'] for item in items],
        }


class SafeTrainingBatches(Sampler):
    """Retain every utterance and merge a final singleton for BatchNorm safety."""
    def __init__(self, n, batch_size, seed):
        if n < 2 or batch_size < 2:
            raise ValueError('BatchNorm training requires at least two samples and batch-size >= 2.')
        self.n, self.batch_size = n, batch_size
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        order = torch.randperm(self.n, generator=self.generator).tolist()
        chunks = [order[i:i + self.batch_size] for i in range(0, self.n, self.batch_size)]
        if len(chunks) > 1 and len(chunks[-1]) == 1:
            chunks[-2].extend(chunks.pop())
        yield from chunks

    def __len__(self):
        count = math.ceil(self.n / self.batch_size)
        return count - int(count > 1 and self.n % self.batch_size == 1)


def make_loader(rows, features, indices, wav_root, speaker_classes, batch_size, workers, seed, max_seconds, training=False):
    dataset = AudioDataset(rows, features, indices, wav_root, speaker_classes, max_seconds)
    kwargs = dict(dataset=dataset, num_workers=workers, collate_fn=AudioCollator(max_seconds), worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed + 50000), pin_memory=torch.cuda.is_available())
    if training:
        return DataLoader(batch_sampler=SafeTrainingBatches(len(dataset), batch_size, seed), **kwargs)
    return DataLoader(batch_size=batch_size, shuffle=False, **kwargs)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
