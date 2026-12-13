"""Small, prespecified SAT search using validation scores only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from ser_revision.common import sha256_file, write_json


PRESETS = {
    'legacy_original': {'sat_mode': 'legacy', 'sat_alpha_max': 0.02, 'sat_lambda_max': 0.003},
    'legacy_stronger': {'sat_mode': 'legacy', 'sat_alpha_max': 0.2, 'sat_lambda_max': 0.003},
    'decoupled_003': {'sat_mode': 'decoupled', 'sat_alpha_max': 0.003, 'sat_lambda_max': 1.0},
    'decoupled_010': {'sat_mode': 'decoupled', 'sat_alpha_max': 0.01, 'sat_lambda_max': 1.0},
}
COPIED_OPTIONS = [
    'manifest', 'features', 'wav_root', 'model_dir', 'epochs', 'batch_size', 'accum_steps',
    'threads', 'lr_backbone', 'lr_heads', 'lr_warmup', 'unfreeze_last_n', 'extra_ffn',
    'lstm_hidden', 'lstm_layers', 'sat_warmup', 'max_seconds', 'split_seed', 'test_fraction',
    'validation_fraction', 'test_history', 'probe_split_seed', 'probe_epochs',
    'probe_patience', 'probe_lr',
]


def training_cli(source, destination, seeds, experiments, preset, device, workers):
    args = source['args']
    result = []
    for name in COPIED_OPTIONS:
        result.extend(['--' + name.replace('_', '-'), str(args[name])])
    for name in ['probe_heads', 'probe_seeds']:
        result.extend(['--' + name.replace('_', '-'), *map(str, args[name])])
    result.extend(['--out-dir', str(destination), '--seeds', *map(str, seeds),
                   '--experiments', *experiments, '--device', device, '--workers', str(workers),
                   '--development-only'])
    for name, value in preset.items():
        result.extend(['--' + name.replace('_', '-'), str(value)])
    for name in ['amp', 'synthetic_test_only']:
        if args.get(name):
            result.append('--' + name.replace('_', '-'))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-run-config', required=True, help='run_config.json from the existing run. Data paths and shared training settings are reused.')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='cuda')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--confirm-selection', help='Freeze the recipe in a pilot validation_selection.json; run C and SAT over all requested seeds.')
    parser.add_argument('--plan-only', action='store_true', help='Print commands and the prespecified search without loading torch, creating files or training.')
    args = parser.parse_args(argv)
    config_path = Path(args.from_run_config).resolve()
    source = json.loads(config_path.read_text())
    seeds = args.seeds or ([13, 42, 2026] if args.confirm_selection else [13])
    if len(seeds) != len(set(seeds)) or args.workers < 0:
        parser.error('Provide unique seeds and a nonnegative worker count.')
    root = Path(args.out_dir).resolve()
    if not args.plan_only and root.exists() and any(root.iterdir()):
        raise FileExistsError('Use a new empty output directory; existing experiments are preserved.')
    jobs = []
    selected = None
    if args.confirm_selection:
        selected = json.loads(Path(args.confirm_selection).read_text())
        if selected['source_config_sha256'] != sha256_file(config_path):
            raise ValueError('Confirmation must reuse the source configuration from the pilot.')
        name = selected['chosen_preset']
        if selected['preset'] != PRESETS[name]:
            raise ValueError('The locked preset does not match this source version.')
        if len(seeds) < 3:
            parser.error('Confirmation requires at least three prespecified training seeds.')
        jobs.append(('confirmation', ['C_gate', 'E_gate_SAT_noCB'], selected['preset']))
    else:
        jobs.append(('baseline', ['C_gate'], PRESETS['legacy_original']))
        jobs.extend((name, ['E_gate_SAT_noCB'], preset) for name, preset in PRESETS.items())
    plan = {
        'stage': 'confirmation' if selected else 'pilot',
        'source_config': str(config_path), 'source_config_sha256': sha256_file(config_path),
        'seeds': seeds, 'selection_rule': 'Maximum mean validation emotion UAR for SAT across every prespecified seed; preset insertion order breaks ties. Probe validation scores are diagnostic only.',
        'test_evaluations': 0,
        'synthetic_test_only': bool(source['args'].get('synthetic_test_only')),
        'test_history': source['args']['test_history'],
        'jobs': [{'name': name, 'experiments': exps, 'preset': preset,
                  'argv': training_cli(source, root / name, seeds, exps, preset, args.device, args.workers)}
                 for name, exps, preset in jobs],
    }
    if args.plan_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return plan
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / 'search_plan.json', plan)
    from ser_revision.train import main as train
    all_results = {}
    for job in plan['jobs']:
        all_results[job['name']] = train(job['argv'])
    if selected:
        write_json(root / 'confirmation.json', {
            'locked_selection': selected, 'seeds': seeds,
            'development_run': str(root / 'confirmation'), 'test_evaluations': 0,
            'note': 'This stage does not select a new recipe or discard any training seed.',
        })
        print('Confirmation finished. Review validation results for all seeds before final evaluation.')
    else:
        scores = {name: statistics.mean(r['best_val_uar'] for r in all_results[name]) for name in PRESETS}
        chosen = max(PRESETS, key=lambda name: scores[name])
        selection = {
            'source_config_sha256': sha256_file(config_path), 'chosen_preset': chosen,
            'preset': PRESETS[chosen], 'validation_uar_by_preset': scores,
            'baseline_mean_validation_uar': statistics.mean(r['best_val_uar'] for r in all_results['baseline']),
            'seeds': seeds, 'selection_rule': plan['selection_rule'],
            'synthetic_test_only': plan['synthetic_test_only'], 'test_evaluations': 0,
            'note': 'A pilot choice is not evidence of test improvement or statistical significance. Confirm the frozen recipe with the full seed set.',
        }
        write_json(root / 'validation_selection.json', selection)
        print(json.dumps(selection, ensure_ascii=False, indent=2))
    return all_results


if __name__ == '__main__':
    main()
