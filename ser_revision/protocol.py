from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, recall_score, f1_score
from sklearn.model_selection import GroupShuffleSplit

from .common import fingerprint


def classification_metrics(true, pred, num_classes):
    true, pred = np.asarray(true), np.asarray(pred)
    if true.shape != pred.shape or true.ndim != 1 or not len(true):
        raise ValueError('Metrics require nonempty aligned one-dimensional labels.')
    if not np.isin(true, np.arange(num_classes)).all() or not np.isin(pred, np.arange(num_classes)).all():
        raise ValueError('Labels outside explicitly defined class set.')
    labels = np.arange(num_classes)
    return {
        'acc': float(accuracy_score(true, pred)),
        'uar': float(recall_score(true, pred, labels=labels, average='macro', zero_division=0)),
        'macro_f1': float(f1_score(true, pred, labels=labels, average='macro', zero_division=0)),
    }


def make_ser_split(rows, split_seed=42, test_fraction=0.2, validation_fraction=0.15):
    # validation_fraction is a fraction of the outer TRAIN identities.
    if not 0 < test_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError('Split fractions must be between zero and one.')
    ids = np.arange(len(rows))
    speakers = np.asarray([r['speaker_id'] for r in rows])
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=split_seed)
    outer_train, test = next(splitter.split(ids, groups=speakers))
    inner = GroupShuffleSplit(n_splits=1, test_size=validation_fraction, random_state=split_seed + 1)
    train_local, val_local = next(inner.split(outer_train, groups=speakers[outer_train]))
    result = {'train': outer_train[train_local].tolist(), 'val': outer_train[val_local].tolist(), 'test': test.tolist()}
    validate_ser_split(rows, result)
    return result


def validate_ser_split(rows, split):
    arrays = [list(split[name]) for name in ['train', 'val', 'test']]
    flat = [i for indices in arrays for i in indices]
    if len(flat) != len(set(flat)) or set(flat) != set(range(len(rows))):
        raise ValueError('SER splits must partition every manifest row exactly once.')
    speaker_sets = [{rows[i]['speaker_id'] for i in values} for values in arrays]
    for i, values in enumerate(arrays):
        if not values:
            raise ValueError('SER split is empty.')
        if {rows[k]['emotion_id'] for k in values} != set(range(6)):
            raise ValueError('Every SER split must contain all six emotion classes.')
        for j in range(i):
            if speaker_sets[i] & speaker_sets[j]:
                raise ValueError('Speaker overlap across SER splits.')


def make_probe_split(rows, ser_train_indices, split_seed=777, val_fraction=0.2, test_fraction=0.2):
    if min(val_fraction, test_fraction) <= 0 or val_fraction + test_fraction >= 1:
        raise ValueError('Probe fractions must leave nonempty probe training data.')
    rng = np.random.default_rng(split_seed)
    train_speakers = sorted({rows[i]['speaker_id'] for i in ser_train_indices})
    mapping = {speaker: k for k, speaker in enumerate(train_speakers)}
    result = {'train': [], 'val': [], 'test': [], 'speaker_classes': train_speakers, 'split_seed': split_seed}
    for speaker in train_speakers:
        candidates = sorted([i for i in ser_train_indices if rows[i]['speaker_id'] == speaker], key=lambda i: rows[i]['sample_id'])
        n = len(candidates)
        nval, ntest = max(1, int(n * val_fraction)), max(1, int(n * test_fraction))
        if nval + ntest >= n:
            raise ValueError(f'Not enough utterances for independent probe train/val/test: {speaker}')
        perm = rng.permutation(candidates).tolist()
        result['val'].extend(perm[:nval])
        result['test'].extend(perm[nval:nval + ntest])
        result['train'].extend(perm[nval + ntest:])
    for part in ['train', 'val', 'test']:
        result[part].sort()
        if {mapping[rows[i]['speaker_id']] for i in result[part]} != set(range(len(mapping))):
            raise ValueError('Every probe split must contain every actual probe identity.')
    combined = [i for part in ['train', 'val', 'test'] for i in result[part]]
    if len(combined) != len(set(combined)) or set(combined) != set(ser_train_indices):
        raise ValueError('Probe must partition SER TRAIN utterances exactly once.')
    return result


def split_description(rows, split):
    return {
        name: {
            'sample_ids': [rows[i]['sample_id'] for i in split[name]],
            'speaker_ids': sorted({rows[i]['speaker_id'] for i in split[name]}),
            'n_samples': len(split[name]),
        } for name in ['train', 'val', 'test']
    }


def fit_standardizer(values, train_indices):
    train = np.asarray(values[train_indices], dtype=np.float64)
    if not len(train) or not np.isfinite(train).all():
        raise ValueError('Cannot fit scaler on empty/non-finite training features.')
    mean, scale = train.mean(axis=0), train.std(axis=0, ddof=0)
    scale[scale < 1e-8] = 1.0
    return mean.astype(np.float32), scale.astype(np.float32)


def sat_schedule(epoch, epochs, enabled, warmup_epochs, alpha_max, lambda_max):
    if not enabled or epoch <= warmup_epochs:
        return 0.0, 0.0
    if epochs <= warmup_epochs:
        raise ValueError('SAT requires at least one epoch after warmup.')
    t = min(1.0, (epoch - warmup_epochs) / (epochs - warmup_epochs))
    return alpha_max * t, lambda_max * t


def sat_training_schedule(epoch, epochs, enabled, warmup_epochs, alpha_max, lambda_max, mode='legacy'):
    """Return GRL scale and speaker-loss weight, explicitly separating objectives.

    legacy retains the two original ramps byte-for-byte in behavior.
    decoupled trains the speaker head at full loss weight from epoch 1;
    only the encoder's reversed gradient is warmed up and ramped.
    """
    if mode == 'legacy':
        return sat_schedule(epoch, epochs, enabled, warmup_epochs, alpha_max, lambda_max)
    if mode != 'decoupled':
        raise ValueError('Unknown SAT training mode.')
    if not enabled:
        return 0.0, 0.0
    if lambda_max != 1.0:
        raise ValueError('Decoupled mode requires speaker-loss weight 1.0.')
    if epochs <= warmup_epochs:
        raise ValueError('SAT requires at least one epoch after warmup.')
    progress = max(0.0, min(1.0, (epoch - warmup_epochs) / (epochs - warmup_epochs)))
    return alpha_max * progress, 1.0


def lr_factor(epoch, epochs, warmup_epochs):
    warmup_epochs = min(max(0, warmup_epochs), epochs)
    if warmup_epochs and epoch <= warmup_epochs:
        return epoch / warmup_epochs
    # LR is sampled at the BEGINNING of an epoch; final training epoch still updates.
    progress = (epoch - warmup_epochs - 1) / max(1, epochs - warmup_epochs)
    return float(0.5 * (1 + np.cos(np.pi * progress)))
