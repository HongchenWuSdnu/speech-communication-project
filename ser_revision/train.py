from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .common import environment_info, fingerprint, jsonable, seed_all, sha256_file, write_csv, write_json
from .data import EMOTIONS, load_manifest, load_feature_bundle, manifest_fingerprint, verify_audio_files
from .model import EXPERIMENTS, SERModel
from .probe import run_probes
from .protocol import classification_metrics, fit_standardizer, make_ser_split, make_probe_split, sat_training_schedule, lr_factor, split_description
from .torch_data import make_loader, to_device


def batch_windows(loader, accumulation):
    window = []
    for batch in loader:
        window.append(batch)
        if len(window) == accumulation:
            yield window
            window = []
    if window:
        yield window


def train_epoch(model, loader, optimizer, device, alpha, lam, accumulation, amp=False, scaler=None):
    model.train()
    if scaler is None:
        scaler = torch.amp.GradScaler('cuda', enabled=amp)
    count, emotion_loss_sum, speaker_loss_sum, speaker_correct = 0, 0.0, 0.0, 0
    optimizer_steps = 0
    diagnostics = {'emo_grad_norm_at_fuse': 0.0, 'adv_grad_norm_at_fuse': 0.0, 'adv_to_emo_grad_ratio_at_fuse': 0.0}
    have_diagnostics = False
    for window in batch_windows(loader, accumulation):
        optimizer.zero_grad(set_to_none=True)
        denominator = sum(len(batch['emotion']) for batch in window)
        for batch in window:
            moved = to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                output = model(moved['waveforms'], moved['lengths'], moved['traditional'], alpha)
                emotion_loss = F.cross_entropy(output['emotion_logits'], moved['emotion'])
                speaker_loss = None
                if model.experiment.sat:
                    if (moved['speaker'] < 0).any():
                        raise ValueError('Unknown speaker identity in SER TRAIN batch.')
                    speaker_loss = F.cross_entropy(output['speaker_logits'], moved['speaker'])
                loss = emotion_loss + lam * speaker_loss if speaker_loss is not None else emotion_loss
                loss = loss * (len(batch['emotion']) / denominator)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss; stop instead of emitting a result.')
            if not have_diagnostics:
                diagnostic_scale = scaler.get_scale() if amp else 1.0
                emo_gradient = torch.autograd.grad(emotion_loss * diagnostic_scale, output['h_fuse'], retain_graph=True)[0]
                emo_norm = float(emo_gradient.detach().float().norm()) / diagnostic_scale
                adv_norm = 0.0
                if speaker_loss is not None and lam > 0:
                    # grad_reverse already applies -alpha; multiplying by lambda
                    # gives the actual adversarial contribution at this representation.
                    gradient = torch.autograd.grad(speaker_loss * diagnostic_scale, output['h_fuse'], retain_graph=True)[0]
                    adv_norm = lam * float(gradient.detach().float().norm()) / diagnostic_scale
                diagnostics = {'emo_grad_norm_at_fuse': emo_norm, 'adv_grad_norm_at_fuse': adv_norm, 'adv_to_emo_grad_ratio_at_fuse': adv_norm / max(emo_norm, 1e-12)}
                have_diagnostics = True
            scaler.scale(loss).backward()
            n = len(batch['emotion'])
            emotion_loss_sum += float(emotion_loss.detach()) * n
            if speaker_loss is not None:
                speaker_loss_sum += float(speaker_loss.detach()) * n
                speaker_correct += int((output['speaker_logits'].argmax(dim=1) == moved['speaker']).sum())
            count += n
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(norm):
            raise FloatingPointError('Non-finite parameter gradient norm.')
        scaler.step(optimizer)
        scaler.update()
        optimizer_steps += 1
    if count != len(loader.dataset):
        raise RuntimeError('Training loader lost or duplicated utterances.')
    return {
        'train_emotion_loss': emotion_loss_sum / count,
        'train_speaker_loss': speaker_loss_sum / count if model.experiment.sat else None,
        'train_speaker_acc': speaker_correct / count if model.experiment.sat else None,
        'training_samples_seen': count,
        'optimizer_steps': optimizer_steps,
        **diagnostics,
    }


@torch.inference_mode()
def evaluate_ser(model, loader, device):
    model.eval()
    truths, predictions, probabilities, indices = [], [], [], []
    loss_sum = 0.0
    for batch in loader:
        moved = to_device(batch, device)
        output = model(moved['waveforms'], moved['lengths'], moved['traditional'], alpha=0.0)
        logits = output['emotion_logits']
        loss_sum += float(F.cross_entropy(logits, moved['emotion'], reduction='sum'))
        truths.extend(batch['emotion'].tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
        probabilities.extend(logits.softmax(dim=1).float().cpu().tolist())
        indices.extend(batch['indices'])
    metrics = classification_metrics(truths, predictions, 6)
    metrics['loss'] = loss_sum / len(truths)
    return metrics, {'indices': indices, 'true': truths, 'predicted': predictions, 'probabilities': probabilities}


def choose_device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('--device cuda requested but CUDA is unavailable.')
    return torch.device(name)


def build_optimizer(model, args):
    groups = []
    backbone = [p for p in model.backbone.parameters() if p.requires_grad]
    if backbone:
        groups.append({'params': backbone, 'lr': args.lr_backbone, 'base_lr': args.lr_backbone})
    groups.append({'params': [p for name, p in model.named_parameters() if p.requires_grad and not name.startswith('backbone.')], 'lr': args.lr_heads, 'base_lr': args.lr_heads})
    return torch.optim.AdamW(groups, weight_decay=1e-4)


def sanity_one(args, rows, scaled_features, ser_split, speaker_classes, experiment, seed, device):
    seed_all(seed)
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    model = SERModel(args.model_dir, experiment, len(speaker_classes), args.unfreeze_last_n, args.extra_ffn, args.lstm_hidden, args.lstm_layers).to(device)
    chosen = ser_split['train'][:args.batch_size]
    loader = make_loader(rows, scaled_features, chosen, args.wav_root, speaker_classes, args.batch_size, args.workers, seed, args.max_seconds, training=True)
    optimizer = build_optimizer(model, args)
    alpha = args.sat_alpha_max if experiment.sat else 0.0
    lam = args.sat_lambda_max if experiment.sat else 0.0
    result = train_epoch(model, loader, optimizer, device, alpha, lam, 1, args.amp)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    report = {
        'status': 'single_batch_check_passed',
        'full_experiment': False,
        'emotion_test_evaluations': 0,
        'experiment': experiment.name,
        'seed': seed,
        'actual_batch_size': len(chosen),
        'wall_seconds': time.time() - started,
        'peak_cuda_allocated_gib': torch.cuda.max_memory_allocated(device) / 1024 ** 3 if device.type == 'cuda' else None,
        'peak_cuda_reserved_gib': torch.cuda.max_memory_reserved(device) / 1024 ** 3 if device.type == 'cuda' else None,
        'alpha': alpha,
        'lambda': lam,
        'synthetic_test_only': args.synthetic_test_only,
        'note': 'One throwaway optimizer step on training utterances, with no SER validation/test scores or saved research model. SAT sanity check uses max strengths to exercise gradients, not the warmup schedule.',
        **result,
    }
    write_json(Path(args.out_dir) / f'sanity_{experiment.name}_seed{seed}.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    del model, optimizer
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return report


def run_one(args, rows, scaled_features, scaler_mean, scaler_scale, ser_split, probe_split, experiment, seed, device):
    seed_all(seed)
    folder = Path(args.out_dir) / f'seed{seed}' / experiment.name
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / 'state.json', {'status': 'running', 'stage': 'model_initialization'})
    speaker_classes = probe_split['speaker_classes']
    model = SERModel(args.model_dir, experiment, len(speaker_classes), args.unfreeze_last_n, args.extra_ffn, args.lstm_hidden, args.lstm_layers).to(device)
    write_json(folder / 'model.json', model.description())
    train_loader = make_loader(rows, scaled_features, ser_split['train'], args.wav_root, speaker_classes, args.batch_size, args.workers, seed, args.max_seconds, training=True)
    val_loader = make_loader(rows, scaled_features, ser_split['val'], args.wav_root, speaker_classes, args.batch_size, args.workers, seed, args.max_seconds)
    backbone_parameters = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = build_optimizer(model, args)
    amp_scaler = torch.amp.GradScaler('cuda', enabled=args.amp)
    history, best_val, best_epoch = [], -1.0, 0
    started = time.time()
    try:
        for epoch in range(1, args.epochs + 1):
            alpha, lam = sat_training_schedule(epoch, args.epochs, experiment.sat, args.sat_warmup, args.sat_alpha_max, args.sat_lambda_max, args.sat_mode)
            factor = lr_factor(epoch, args.epochs, args.lr_warmup)
            for group in optimizer.param_groups:
                group['lr'] = group['base_lr'] * factor
            training = train_epoch(model, train_loader, optimizer, device, alpha, lam, args.accum_steps, args.amp, amp_scaler)
            validation, _ = evaluate_ser(model, val_loader, device)
            row = {'epoch': epoch, 'alpha': alpha, 'lambda': lam, 'alpha_times_lambda': alpha * lam, 'lr_factor': factor, 'lr_backbone': args.lr_backbone * factor if backbone_parameters else 0.0, 'lr_heads': args.lr_heads * factor, **training, **{'val_' + key: value for key, value in validation.items()}}
            history.append(row)
            write_csv(folder / 'history.csv', history, list(history[0]))
            if validation['uar'] > best_val:
                best_val, best_epoch = validation['uar'], epoch
                checkpoint = {
                    'model': {key: value.detach().cpu() for key, value in model.state_dict().items()},
                    'experiment': asdict(experiment),
                    'seed': seed,
                    'best_epoch': best_epoch,
                    'best_val_uar': best_val,
                    'train_speaker_classes': speaker_classes,
                    'emotion_classes': list(EMOTIONS),
                    'traditional_mean': torch.from_numpy(scaler_mean),
                    'traditional_scale': torch.from_numpy(scaler_scale),
                    'manifest_sha256': manifest_fingerprint(rows),
                    'args': jsonable(vars(args)),
                }
                temporary = folder / 'best.pt.partial'
                torch.save(checkpoint, temporary)
                temporary.replace(folder / 'best.pt')
                del checkpoint
            print(f'{experiment.name} seed={seed} epoch={epoch}/{args.epochs} trainCE={training["train_emotion_loss"]:.4f} valUAR={validation["uar"] * 100:.2f}% alpha={alpha:.6g} lambda={lam:.6g}', flush=True)
        # Test loader is created only AFTER checkpoint selection is finished.
        checkpoint = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model'], strict=True)
        del checkpoint
        test = None
        if not args.development_only:
            test_loader = make_loader(rows, scaled_features, ser_split['test'], args.wav_root, speaker_classes, args.batch_size, args.workers, seed, args.max_seconds)
            test, predictions = evaluate_ser(model, test_loader, device)
            prediction_rows = []
            for i, true, predicted, probs in zip(predictions['indices'], predictions['true'], predictions['predicted'], predictions['probabilities']):
                prediction_rows.append({'sample_id': rows[i]['sample_id'], 'speaker_id': rows[i]['speaker_id'], 'true_emotion': EMOTIONS[true], 'predicted_emotion': EMOTIONS[predicted], **{'p_' + token: probability for token, probability in zip(EMOTIONS, probs)}})
            write_csv(folder / 'test_predictions.csv', prediction_rows, list(prediction_rows[0]))
        result = {
            'experiment': experiment.name,
            'seed': seed,
            'best_epoch': best_epoch,
            'best_val_uar': best_val,
            'test_evaluations': 0 if args.development_only else 1,
            'evaluation_stage': 'development' if args.development_only else 'final',
            'validation': {key: history[best_epoch - 1]['val_' + key] for key in ['acc', 'uar', 'macro_f1', 'loss']},
            'selection_rule': 'validation emotion UAR only; earliest epoch breaks ties',
            'metric_units': 'fraction',
            'synthetic_test_only': args.synthetic_test_only,
            'training_wall_seconds': time.time() - started,
            'train_speaker_count': len(speaker_classes),
            'train_speaker_uniform_chance': 1 / len(speaker_classes),
            'sat_enabled': experiment.sat,
            'sat_mode': args.sat_mode,
            'sat_alpha_max': args.sat_alpha_max if experiment.sat else 0.0,
            'sat_lambda_max': args.sat_lambda_max if experiment.sat else 0.0,
            'best_checkpoint_alpha': history[best_epoch - 1]['alpha'],
            'best_checkpoint_lambda': history[best_epoch - 1]['lambda'],
            'best_checkpoint_saw_nonzero_adversarial_signal': bool(history[best_epoch - 1]['alpha_times_lambda'] > 0),
        }
        if test is not None:
            result['test'] = test
        write_json(folder / 'emotion_results.json', result)
        if experiment.sat and not result['best_checkpoint_saw_nonzero_adversarial_signal']:
            print(f'NOTICE: {experiment.name} best checkpoint was selected before SAT became active. This result cannot support a claim of effective adversarial training.', flush=True)
        if not args.skip_probe:
            write_json(folder / 'state.json', {'status': 'running', 'stage': 'independent_speaker_probe'})
            extraction_loader = make_loader(rows, scaled_features, ser_split['train'], args.wav_root, speaker_classes, args.batch_size, args.workers, args.probe_split_seed, args.max_seconds)
            result['probes'] = run_probes(model, extraction_loader, rows, probe_split, device, folder / 'probes', args.probe_heads, args.probe_seeds, args.probe_epochs, args.probe_patience, args.probe_lr, evaluate_test=not args.development_only)
        write_json(folder / 'results.json', result)
        write_json(folder / 'state.json', {'status': 'complete'})
        return result
    except Exception as exc:
        write_json(folder / 'state.json', {'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)})
        raise


def build_parser():
    parser = argparse.ArgumentParser(description='Revised CREMA-D training: explicit identity alignment, validation selection and independent speaker probes.')
    for name in ['manifest', 'features', 'wav-root', 'model-dir', 'out-dir']:
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--experiments', nargs='+', choices=list(EXPERIMENTS), default=['A_base', 'C_gate', 'E_gate_SAT_noCB'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[13, 42, 2026])
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--accum-steps', type=int, default=2)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--amp', action='store_true', help='CUDA float16 autocast; default off.')
    parser.add_argument('--lr-backbone', type=float, default=1e-5)
    parser.add_argument('--lr-heads', type=float, default=5e-4)
    parser.add_argument('--lr-warmup', type=int, default=5)
    parser.add_argument('--unfreeze-last-n', type=int, default=2)
    parser.add_argument('--extra-ffn', type=int, default=2048)
    parser.add_argument('--lstm-hidden', type=int, default=64)
    parser.add_argument('--lstm-layers', type=int, default=2)
    parser.add_argument('--sat-warmup', type=int, default=8)
    parser.add_argument('--sat-alpha-max', type=float, default=0.02)
    parser.add_argument('--sat-lambda-max', type=float, default=0.003)
    parser.add_argument('--sat-mode', choices=['legacy', 'decoupled'], default='legacy', help='legacy preserves the original two ramps. decoupled trains the speaker head with loss weight 1 from epoch 1; --sat-alpha-max controls only the encoder reversal and --sat-lambda-max must be 1.')
    parser.add_argument('--development-only', action='store_true', help='Train and select on validation data. Evaluate neither the SER test split nor the probe test split; emit no test scores.')
    parser.add_argument('--max-seconds', type=float, default=3.0)
    parser.add_argument('--split-seed', type=int, default=42)
    parser.add_argument('--test-fraction', type=float, default=0.2)
    parser.add_argument('--validation-fraction', type=float, default=0.15, help='Fraction of OUTER TRAIN identities reserved for validation.')
    parser.add_argument('--test-history', default='Outer split may have participated in model selection in legacy experiments; report as exploratory.')
    parser.add_argument('--probe-split-seed', type=int, default=777)
    parser.add_argument('--probe-heads', nargs='+', choices=['linear', 'mlp'], default=['linear', 'mlp'])
    parser.add_argument('--probe-seeds', nargs='+', type=int, default=[101, 202, 303])
    parser.add_argument('--probe-epochs', type=int, default=100)
    parser.add_argument('--probe-patience', type=int, default=15)
    parser.add_argument('--probe-lr', type=float, default=1e-3)
    parser.add_argument('--skip-probe', action='store_true', help='Debug emotion-only run; emits no speaker-leakage result.')
    parser.add_argument('--check-only', action='store_true', help='Validate data, split and provenance; no model initialization or training.')
    parser.add_argument('--sanity-only', action='store_true', help='One throwaway training batch per experiment; report gradients and CUDA peak memory, with no validation/test results.')
    parser.add_argument('--synthetic-test-only', action='store_true', help='Allow deliberately synthetic test features; all outputs are marked as tests.')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.check_only and args.sanity_only:
        parser.error('--check-only and --sanity-only are mutually exclusive.')
    if min(args.epochs, args.accum_steps, args.probe_epochs, args.threads, args.lstm_layers) < 1 or args.batch_size < 2 or args.workers < 0:
        parser.error('Epochs, accumulation, probe epochs, threads and LSTM layers must be positive; batch-size >= 2, workers >= 0.')
    if args.max_seconds <= 0 or args.lr_backbone <= 0 or args.lr_heads <= 0 or args.probe_lr <= 0 or args.sat_alpha_max < 0 or args.sat_lambda_max < 0 or args.sat_warmup < 0 or args.lr_warmup < 0:
        parser.error('Invalid preprocessing, LR, warmup or adversarial strength.')
    for values in [args.seeds, args.experiments, args.probe_seeds, args.probe_heads]:
        if len(values) != len(set(values)):
            parser.error('Duplicate seeds, experiments or probe heads would overwrite results.')
    if any(EXPERIMENTS[name].sat for name in args.experiments) and (args.epochs <= args.sat_warmup or min(args.sat_alpha_max, args.sat_lambda_max) <= 0):
        parser.error('SAT-labelled experiments need positive strengths and epochs > sat-warmup.')
    if args.sat_mode == 'decoupled' and args.sat_lambda_max != 1.0:
        parser.error('--sat-mode decoupled requires --sat-lambda-max 1.')
    device = choose_device(args.device)
    if args.amp and device.type != 'cuda':
        parser.error('--amp is enabled only for CUDA runs.')
    torch.set_num_threads(args.threads)
    destination = Path(args.out_dir)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f'Choose a new empty run output directory: {destination}')
    rows = load_manifest(args.manifest)
    values, feature_meta = load_feature_bundle(args.features, rows, 16000, args.max_seconds, allow_synthetic=args.synthetic_test_only)
    verify_audio_files(rows, args.wav_root)
    ser_split = make_ser_split(rows, args.split_seed, args.test_fraction, args.validation_fraction)
    probe_split = make_probe_split(rows, ser_split['train'], args.probe_split_seed)
    mean, scale = fit_standardizer(values, ser_split['train'])
    scaled = np.asarray((values - mean) / scale, dtype=np.float32)
    if not (Path(args.model_dir) / 'config.json').is_file():
        raise FileNotFoundError('Local model directory must include config.json and pretrained weights.')
    backbone_config = json.loads((Path(args.model_dir) / 'config.json').read_text())
    if backbone_config.get('model_type') != 'wav2vec2':
        raise ValueError('This revision requires a wav2vec2 backbone.')
    if backbone_config.get('synthetic_test_only') and not args.synthetic_test_only:
        raise ValueError('Random smoke-test backbone is not a pretrained research model.')
    if not args.synthetic_test_only and (backbone_config.get('hidden_size') != 768 or backbone_config.get('num_hidden_layers') != 12):
        raise ValueError('Real experiments in this revision require the original wav2vec2-base architecture (768 hidden, 12 layers).')
    backbone_files = [Path(args.model_dir) / 'config.json']
    backbone_files += sorted(Path(args.model_dir).glob('model*.safetensors'))
    backbone_files += sorted(Path(args.model_dir).glob('pytorch_model*.bin'))
    if len(backbone_files) == 1:
        raise FileNotFoundError('No model*.safetensors or pytorch_model*.bin weights found in --model-dir.')
    destination.mkdir(parents=True, exist_ok=True)
    source_manifest = destination / 'manifest.csv'
    write_csv(source_manifest, rows, list(rows[0]))
    ser_description = split_description(rows, ser_split)
    probe_description = split_description(rows, probe_split)
    write_json(destination / 'ser_split.json', {'indices': ser_split, 'membership': ser_description, 'split_seed': args.split_seed, 'manifest_sha256': manifest_fingerprint(rows)})
    write_json(destination / 'probe_split.json', {'indices': {k: probe_split[k] for k in ['train', 'val', 'test']}, 'membership': probe_description, 'speaker_classes': probe_split['speaker_classes'], 'split_seed': args.probe_split_seed, 'split_fingerprint': fingerprint(probe_description), 'scope': 'SER training identities and utterances only'})
    write_json(destination / 'traditional_scaler.json', {'mean': mean, 'scale': scale, 'fit_sample_ids': ser_description['train']['sample_ids']})
    config = {'args': vars(args), 'device': str(device), 'manifest_sha256': manifest_fingerprint(rows), 'features_file_sha256': sha256_file(args.features), 'backbone_files_sha256': {p.name: sha256_file(p) for p in backbone_files}, 'feature_metadata': feature_meta, 'metric_units': 'fraction', 'model_selection': 'validation emotion UAR only', 'test_history': args.test_history, 'environment': environment_info()}
    write_json(destination / 'run_config.json', config)
    print(json.dumps({name: {'samples': part['n_samples'], 'speakers': len(part['speaker_ids'])} for name, part in ser_description.items()}, indent=2), flush=True)
    if args.check_only:
        report = {'status': 'data_preflight_passed', 'model_weights_loaded': False, 'training_performed': False, 'manifest_sha256': manifest_fingerprint(rows)}
        write_json(destination / 'check_report.json', report)
        print(json.dumps(report), flush=True)
        return []
    if args.sanity_only:
        reports = [sanity_one(args, rows, scaled, ser_split, probe_split['speaker_classes'], EXPERIMENTS[name], seed, device) for seed in args.seeds for name in args.experiments]
        write_json(destination / 'state.json', {'status': 'single_batch_checks_complete', 'full_experiment': False, 'checks_completed': len(reports)})
        return reports
    results = []
    for seed in args.seeds:
        for name in args.experiments:
            result = run_one(args, rows, scaled, mean, scale, ser_split, probe_split, EXPERIMENTS[name], seed, device)
            results.append(result)
            summary_rows = []
            for item in results:
                row = {'experiment': item['experiment'], 'seed': item['seed'], 'best_epoch': item['best_epoch'], 'best_val_uar': item['best_val_uar'], 'evaluation_stage': item['evaluation_stage'], **{('validation_' if args.development_only else 'test_') + k: item['validation' if args.development_only else 'test'][k] for k in ['acc', 'uar', 'macro_f1']}, 'synthetic_test_only': item['synthetic_test_only'], 'best_checkpoint_saw_nonzero_adversarial_signal': item['best_checkpoint_saw_nonzero_adversarial_signal']}
                for head in ['linear', 'mlp']:
                    agg = item.get('probes', {}).get('aggregated_by_head', {}).get(head)
                    prefix = 'probe_' + head + ('_validation' if args.development_only else '')
                    row[prefix + '_uar_mean'] = agg['uar_mean'] if agg else None
                    row[prefix + '_uar_std'] = agg['uar_std'] if agg else None
                summary_rows.append(row)
            write_csv(destination / 'summary.csv', summary_rows, list(summary_rows[0]))
    write_json(destination / 'state.json', {'status': 'complete', 'experiments_completed': len(results), 'synthetic_test_only': args.synthetic_test_only})
    return results


if __name__ == '__main__':
    main()
