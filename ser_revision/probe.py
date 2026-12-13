from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .common import seed_all, write_json, write_csv
from .protocol import classification_metrics, fit_standardizer
from .torch_data import to_device


@torch.inference_mode()
def extract_embeddings(model, loader, device, representation='h_fuse'):
    model.eval()
    arrays, indices = [], []
    for batch in loader:
        moved = to_device(batch, device)
        output = model(moved['waveforms'], moved['lengths'], moved['traditional'], alpha=0.0)
        arrays.append(output[representation].float().cpu().numpy())
        indices.extend(batch['indices'])
    values = np.concatenate(arrays)
    if not np.isfinite(values).all() or len(indices) != len(set(indices)):
        raise ValueError('Invalid or duplicate extracted embeddings.')
    return values, indices


def train_probe(values, labels, split, head, seed, epochs, patience, lr, device, out_dir, evaluate_test=True):
    """split indexes address embedding rows. Identities are already remapped."""
    seed_all(seed)
    classes = len(split['speaker_classes'])
    if set(np.unique(labels).tolist()) != set(range(classes)):
        raise ValueError('Probe labels must be exactly the actual identities 0..S-1.')
    for part in ['train', 'val', 'test']:
        if set(labels[split[part]].tolist()) != set(range(classes)):
            raise ValueError(f'Probe {part} is missing a speaker identity.')
    mean, scale = fit_standardizer(values, split['train'])
    z = torch.as_tensor((values - mean) / scale, dtype=torch.float32, device=device)
    y = torch.as_tensor(labels, dtype=torch.long, device=device)
    net = nn.Linear(z.shape[1], classes) if head == 'linear' else nn.Sequential(nn.Linear(z.shape[1], 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, classes))
    net.to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    best_uar, best_epoch, best_state = -1.0, 0, None
    history = []
    val_indices = torch.as_tensor(split['val'], dtype=torch.long, device=device)
    for epoch in range(1, epochs + 1):
        net.train()
        order = rng.permutation(split['train'])
        loss_sum = 0.0
        for start in range(0, len(order), 256):
            indices = torch.as_tensor(order[start:start + 256], device=device, dtype=torch.long)
            logits = net(z[indices])
            loss = F.cross_entropy(logits, y[indices])
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite speaker probe loss.')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(indices)
        net.eval()
        with torch.inference_mode():
            pred = net(z[val_indices]).argmax(dim=1).cpu().numpy()
        metrics = classification_metrics(labels[split['val']], pred, classes)
        history.append({'epoch': epoch, 'train_loss': loss_sum / len(order), **{'val_' + k: v for k, v in metrics.items()}})
        if metrics['uar'] > best_uar:
            best_uar, best_epoch = metrics['uar'], epoch
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if patience > 0 and epoch - best_epoch >= patience:
            break
    net.load_state_dict(best_state)
    net.eval()
    evaluation_part = 'test' if evaluate_test else 'val'
    evaluation_indices = torch.as_tensor(split[evaluation_part], device=device, dtype=torch.long)
    with torch.inference_mode():
        pred = net(z[evaluation_indices]).argmax(dim=1).cpu().numpy()
    metrics = classification_metrics(labels[split[evaluation_part]], pred, classes)
    folder = Path(out_dir) / f'{head}_seed{seed}'
    folder.mkdir(parents=True, exist_ok=False)
    write_csv(folder / 'history.csv', history, ['epoch', 'train_loss', 'val_acc', 'val_uar', 'val_macro_f1'])
    torch.save({'model': best_state, 'mean': torch.from_numpy(mean), 'scale': torch.from_numpy(scale), 'head': head, 'speaker_classes': split['speaker_classes'], 'seed': seed, 'best_epoch': best_epoch, 'best_val_uar': best_uar}, folder / 'best.pt')
    write_csv(folder / f'{evaluation_part}_predictions.csv', [{'embedding_row': int(index), 'true_speaker': int(labels[index]), 'predicted_speaker': int(p)} for index, p in zip(split[evaluation_part], pred)], ['embedding_row', 'true_speaker', 'predicted_speaker'])
    result = {'head': head, 'seed': seed, 'best_epoch': best_epoch, 'epochs_run': len(history), 'best_val_uar': best_uar, 'test' if evaluate_test else 'validation': metrics, 'speaker_count': classes, 'uniform_chance_uar': 1 / classes, 'test_evaluations': int(evaluate_test), 'metric_units': 'fraction'}
    write_json(folder / 'result.json', result)
    return result


def run_probes(model, loader, rows, probe_split, device, out_dir, heads, seeds, epochs, patience, lr, evaluate_test=True):
    values, indices = extract_embeddings(model, loader, device, representation='h_fuse')
    lookup = {global_index: local for local, global_index in enumerate(indices)}
    if set(indices) != set(probe_split['train'] + probe_split['val'] + probe_split['test']):
        raise ValueError('Probe embeddings must contain SER TRAIN utterances only.')
    local_split = {part: [lookup[i] for i in probe_split[part]] for part in ['train', 'val', 'test']}
    local_split['speaker_classes'] = probe_split['speaker_classes']
    speaker_map = {speaker: i for i, speaker in enumerate(probe_split['speaker_classes'])}
    labels = np.asarray([speaker_map[rows[i]['speaker_id']] for i in indices], dtype=np.int64)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out_dir / 'frozen_embeddings.npz', values=values, speaker_labels=labels, sample_ids=np.asarray([rows[i]['sample_id'] for i in indices]))
    write_json(out_dir / 'local_split.json', {**local_split, 'sample_ids_in_embedding_order': [rows[i]['sample_id'] for i in indices]})
    runs = []
    for head in heads:
        for seed in seeds:
            runs.append(train_probe(values, labels, local_split, head, seed, epochs, patience, lr, device, out_dir, evaluate_test=evaluate_test))
    aggregated = {}
    for head in heads:
        head_runs = [run for run in runs if run['head'] == head]
        aggregated[head] = {}
        for metric in ['acc', 'uar', 'macro_f1']:
            metric_values = np.asarray([run['test' if evaluate_test else 'validation'][metric] for run in head_runs])
            aggregated[head][metric + '_mean'] = float(metric_values.mean())
            aggregated[head][metric + '_std'] = float(metric_values.std(ddof=1)) if len(metric_values) > 1 else 0.0
    result = {'representation': 'h_fuse', 'protocol': 'train_internal_frozen_encoder_independent_probe', 'interpretation': 'Identity decodability among SER training speakers; not an unseen-speaker or privacy guarantee.', 'uniform_chance_uar': 1 / len(speaker_map), 'speaker_classes': probe_split['speaker_classes'], 'aggregated_by_head': aggregated, 'runs': runs, 'metric_units': 'fraction', 'evaluation_split': 'test' if evaluate_test else 'validation'}
    write_json(out_dir / 'results.json', result)
    return result
