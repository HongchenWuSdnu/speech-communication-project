from __future__ import annotations

import csv
import importlib.metadata
import json
import math
from pathlib import Path

import numpy as np

from .common import fingerprint, read_csv, sha256_file, write_csv, write_json


EMOTIONS = ('ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD')
MANIFEST_COLUMNS = ['sample_id', 'relative_path', 'speaker_id', 'emotion', 'emotion_id', 'audio_sha256']
FEATURE_SCHEMA = 'cremad-trad45-v1'


def validate_manifest(rows):
    if not rows:
        raise ValueError('Manifest is empty.')
    seen_ids, seen_paths = set(), set()
    clean = []
    for row in rows:
        if set(MANIFEST_COLUMNS) - set(row):
            raise ValueError('Manifest columns missing: ' + str(set(MANIFEST_COLUMNS) - set(row)))
        sid, rel = row['sample_id'], row['relative_path']
        if not sid or sid in seen_ids or rel in seen_paths:
            raise ValueError(f'Duplicate or empty sample_id/path: {sid}, {rel}')
        if Path(rel).is_absolute() or '..' in Path(rel).parts:
            raise ValueError(f'Expected a path relative to --wav-root: {rel}')
        emotion_id = int(row['emotion_id'])
        if emotion_id not in range(len(EMOTIONS)) or row['emotion'] != EMOTIONS[emotion_id]:
            raise ValueError(f'Emotion token/id mismatch: {sid}')
        if not row['speaker_id']:
            raise ValueError(f'Empty speaker_id: {sid}')
        digest = row['audio_sha256']
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError(f'Invalid audio SHA-256: {sid}')
        seen_ids.add(sid)
        seen_paths.add(rel)
        clean.append({**{k: row[k] for k in MANIFEST_COLUMNS}, 'emotion_id': emotion_id})
    if {r['emotion_id'] for r in clean} != set(range(6)):
        raise ValueError('CREMA-D manifest must include all six emotion classes.')
    return clean


def load_manifest(path):
    return validate_manifest(read_csv(path))


def manifest_fingerprint(rows):
    return fingerprint([{k: row[k] for k in MANIFEST_COLUMNS} for row in rows])


def build_manifest(wav_root):
    root = Path(wav_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    paths = sorted((p for p in root.rglob('*') if p.is_file() and p.suffix.lower() == '.wav' and not p.name.startswith('._')), key=lambda p: p.relative_to(root).as_posix())
    rows = []
    for path in paths:
        parts = path.stem.split('_')
        if len(parts) < 4 or not parts[0].isdigit() or parts[2].upper() not in EMOTIONS:
            raise ValueError(f'Unexpected CREMA-D filename; resolve it instead of silently skipping: {path.name}')
        emotion = parts[2].upper()
        rows.append({
            'sample_id': path.stem,
            'relative_path': path.relative_to(root).as_posix(),
            'speaker_id': parts[0],
            'emotion': emotion,
            'emotion_id': EMOTIONS.index(emotion),
            'audio_sha256': sha256_file(path),
        })
    return validate_manifest(rows)


def verify_audio_files(rows, wav_root):
    root = Path(wav_root).resolve()
    for row in rows:
        path = root / row['relative_path']
        if not path.is_file():
            raise FileNotFoundError(path)
        if sha256_file(path) != row['audio_sha256']:
            raise ValueError(f'Audio bytes changed after manifest creation: {row["sample_id"]}')


def read_audio(path, sample_rate=16000, max_seconds=3.0):
    import soundfile as sf
    from scipy.signal import resample_poly
    waveform, original_rate = sf.read(path, dtype='float32', always_2d=False)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)
    if waveform.ndim != 1 or not len(waveform) or not np.isfinite(waveform).all():
        raise ValueError(f'Invalid/empty/non-finite waveform: {path}')
    if original_rate != sample_rate:
        g = math.gcd(int(original_rate), int(sample_rate))
        waveform = resample_poly(waveform, sample_rate // g, original_rate // g).astype(np.float32)
    waveform = np.asarray(waveform[:round(sample_rate * max_seconds)], dtype=np.float32)
    if len(waveform) < 400:
        raise ValueError(f'Audio shorter than 400 samples after preprocessing: {path}')
    return waveform


def normalize_waveform(waveform):
    # Normalize valid samples only; pad with zeros later.
    return np.asarray((waveform - waveform.mean()) / np.sqrt(waveform.var() + 1e-7), dtype=np.float32)


def traditional_features(waveform, sample_rate=16000):
    import librosa
    mfcc = librosa.feature.mfcc(y=waveform, sr=sample_rate, n_mfcc=40, n_fft=2048, hop_length=512)
    pitch = librosa.yin(waveform, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'), sr=sample_rate, frame_length=2048, hop_length=512)
    scalars = [
        pitch.mean(),
        librosa.feature.zero_crossing_rate(waveform, frame_length=2048, hop_length=512).mean(),
        librosa.feature.spectral_centroid(y=waveform, sr=sample_rate, n_fft=2048, hop_length=512).mean(),
        librosa.feature.spectral_bandwidth(y=waveform, sr=sample_rate, n_fft=2048, hop_length=512).mean(),
        librosa.feature.spectral_rolloff(y=waveform, sr=sample_rate, n_fft=2048, hop_length=512).mean(),
    ]
    vector = np.concatenate([mfcc.mean(axis=1), np.asarray(scalars)]).astype(np.float32)
    if vector.shape != (45,) or not np.isfinite(vector).all():
        raise ValueError('Traditional feature vector must contain 45 finite values.')
    return vector


def feature_metadata(rows, sample_rate, max_seconds, synthetic=False):
    return {
        'schema': FEATURE_SCHEMA,
        'manifest_sha256': manifest_fingerprint(rows),
        'sample_rate': sample_rate,
        'max_seconds': max_seconds,
        'synthetic_test_only': synthetic,
        'extraction_source_sha256': sha256_file(__file__),
        'extraction_dependencies': {name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'librosa', 'soundfile']},
        'traditional_input': 'resampled_clipped_unpadded_audio_without_utterance_normalization',
        'implementation': 'MFCC40_mean+YIN_C2_C7_mean+ZCR_mean+centroid_mean+bandwidth_mean+rolloff_mean; FFT2048 hop512',
    }


def save_feature_bundle(path, rows, values, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(values, dtype=np.float32)
    if values.shape != (len(rows), 45) or not np.isfinite(values).all():
        raise ValueError('Feature bundle shape/values do not match manifest.')
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, sample_ids=np.asarray([r['sample_id'] for r in rows]), speaker_ids=np.asarray([r['speaker_id'] for r in rows]), emotion_ids=np.asarray([r['emotion_id'] for r in rows], dtype=np.int64), audio_sha256=np.asarray([r['audio_sha256'] for r in rows]), values=values, metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)))
    temporary.replace(path)


def load_feature_bundle(path, rows, sample_rate, max_seconds, allow_synthetic=False):
    # No pickle and no anonymous legacy .npy rows.
    with np.load(path, allow_pickle=False) as bundle:
        required = {'sample_ids', 'speaker_ids', 'emotion_ids', 'audio_sha256', 'values', 'metadata_json'}
        if required - set(bundle.files):
            raise ValueError('Feature bundle is missing identity/provenance fields.')
        metadata = json.loads(str(bundle['metadata_json'].item()))
        ids = bundle['sample_ids'].astype(str).tolist()
        if len(ids) != len(set(ids)) or set(ids) != {r['sample_id'] for r in rows}:
            raise ValueError('Feature sample IDs are duplicate/missing/extra.')
        if metadata.get('schema') != FEATURE_SCHEMA or metadata.get('manifest_sha256') != manifest_fingerprint(rows):
            raise ValueError('Feature provenance does not match this manifest.')
        if metadata.get('sample_rate') != sample_rate or not np.isclose(metadata.get('max_seconds', -1), max_seconds):
            raise ValueError('Feature extraction and training audio settings differ.')
        if metadata.get('synthetic_test_only') and not allow_synthetic:
            raise ValueError('Synthetic smoke-test features cannot be used for a real experiment.')
        index = {sid: i for i, sid in enumerate(ids)}
        order = np.asarray([index[r['sample_id']] for r in rows])
        if not np.array_equal(bundle['speaker_ids'][order].astype(str), [r['speaker_id'] for r in rows]):
            raise ValueError('Feature/speaker row alignment mismatch.')
        if not np.array_equal(bundle['emotion_ids'][order], [r['emotion_id'] for r in rows]):
            raise ValueError('Feature/emotion row alignment mismatch.')
        if not np.array_equal(bundle['audio_sha256'][order].astype(str), [r['audio_sha256'] for r in rows]):
            raise ValueError('Feature/audio identity mismatch.')
        values = np.asarray(bundle['values'][order], dtype=np.float32)
    if values.shape != (len(rows), 45) or not np.isfinite(values).all():
        raise ValueError('Feature shape/non-finite values invalid.')
    return values, metadata


def prepare(wav_root, out_dir, sample_rate=16000, max_seconds=3.0):
    destination = Path(out_dir)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f'Choose a new empty output directory: {destination}')
    destination.mkdir(parents=True, exist_ok=True)
    rows = build_manifest(wav_root)
    write_csv(destination / 'manifest.csv', rows, MANIFEST_COLUMNS)
    values = []
    for i, row in enumerate(rows):
        waveform = read_audio(Path(wav_root) / row['relative_path'], sample_rate, max_seconds)
        values.append(traditional_features(waveform, sample_rate))
        if (i + 1) % 100 == 0 or i + 1 == len(rows):
            print(f'Traditional features: {i + 1}/{len(rows)}', flush=True)
    metadata = feature_metadata(rows, sample_rate, max_seconds)
    save_feature_bundle(destination / 'features.npz', rows, values, metadata)
    stats = {'samples': len(rows), 'speakers': len({r['speaker_id'] for r in rows}), 'emotion_counts': {e: sum(r['emotion'] == e for r in rows) for e in EMOTIONS}, **metadata}
    write_json(destination / 'preparation.json', stats)
    return stats
