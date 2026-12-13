#!/usr/bin/env python3
"""Portable path wrapper for the unchanged, recorded development trainer.
New release helper; not an original server dispatcher or a Table 3 evaluator.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def to_cli(settings):
    argv = []
    for key, value in settings.items():
        flag = '--' + key.replace('_', '-')
        if isinstance(value, bool):
            if value:
                argv.append(flag)
        elif value is None:
            raise ValueError('Missing required path/argument: ' + key)
        elif isinstance(value, list):
            if not value:
                raise ValueError('Empty argument list: ' + key)
            argv += [flag, *map(str, value)]
        else:
            argv += [flag, str(value)]
    return argv


def verify_sources(config):
    recorded = read_json(ROOT / config['derived_from'])
    for relative, expected in recorded['environment']['source_sha256'].items():
        path = ROOT / relative
        if not path.is_file() or sha256(path) != expected:
            raise ValueError('Historical source differs from recorded bytes: ' + relative)


def make_plan(args):
    config = read_json(args.config)
    exp = config['experiment']
    if exp not in ['C_gate', 'E_gate_SAT_noCB']:
        raise ValueError('Only the two recorded fixed conditions are supported.')
    expected_sat = exp == 'E_gate_SAT_noCB'
    if config['effective_sat_enabled'] != expected_sat or config['model_components']['sat'] != expected_sat:
        raise ValueError('Explicit SAT switch contradicts the condition.')
    settings = dict(config['args'])
    if (settings['development_only'] is not True or settings['amp'] is not False
            or settings['skip_probe'] or settings['synthetic_test_only']
            or settings['sat_mode'] != 'decoupled'
            or settings['sat_alpha_max'] != .01 or settings['sat_lambda_max'] != 1.):
        raise ValueError('The released fixed validation recipe changed.')
    verify_sources(config)
    seeds = args.seeds if args.seeds is not None else settings['seeds']
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError('Provide a nonempty list of unique seeds.')
    settings.update(manifest=str(args.manifest.resolve()), features=str(args.features.resolve()),
                    wav_root=str(args.wav_root.resolve()), model_dir=str(args.model_dir.resolve()),
                    device=args.device, experiments=[exp])
    if args.workers is not None:
        if args.workers < 0:
            raise ValueError('workers must be nonnegative')
        settings['workers'] = args.workers
    jobs = []
    for seed in seeds:
        job_settings = dict(settings)
        name = ('C' if not expected_sat else 'SAT') + f'_seed{seed}'
        out = args.out_root.resolve() / 'jobs' / name
        job_settings.update(seeds=[seed], out_dir=str(out))
        jobs.append({'name': name, 'experiment': exp, 'seed': seed,
                     'argv': to_cli(job_settings), 'settings': job_settings,
                     'out_dir': str(out), 'threads': settings['threads'], 'device': args.device,
                     'gpu': args.gpu, 'runtime_record': str(args.out_root.resolve() / 'runtime' / (name + '.json')),
                     'config': config, 'strict_input_bytes': args.strict_input_bytes})
    return {'purpose': 'Rerun the archived five-seed development recipe; not final Table 3 evaluation.',
            'config_file': str(args.config.resolve()), 'out_root': str(args.out_root.resolve()),
            'test_evaluations_requested': 0, 'jobs': jobs}


def preflight(spec):
    # Runs inside a fresh process, after deterministic environment variables are set.
    import numpy as np
    from ser_revision.data import load_manifest, manifest_fingerprint, load_feature_bundle
    from ser_revision.protocol import make_ser_split, make_probe_split, fit_standardizer
    config, settings = spec['config'], spec['settings']
    rows = load_manifest(settings['manifest'])
    if manifest_fingerprint(rows) != config['dataset_manifest_semantic_sha256']:
        raise ValueError('Manifest labels/audio hashes differ from the recorded dataset.')
    ser = make_ser_split(rows, settings['split_seed'], settings['test_fraction'], settings['validation_fraction'])
    if ser != read_json(ROOT / 'data_splits/ser_split.json')['indices']:
        raise ValueError('SER split differs from the released split file.')
    probe = make_probe_split(rows, ser['train'], settings['probe_split_seed'])
    expected_probe = read_json(ROOT / 'data_splits/probe_split.json')
    if any(probe[k] != expected_probe['indices'][k] for k in ['train', 'val', 'test']) or probe['speaker_classes'] != expected_probe['speaker_classes']:
        raise ValueError('Probe split/classes differ from the released split file.')
    features, _ = load_feature_bundle(settings['features'], rows, 16000, settings['max_seconds'], allow_synthetic=False)
    mean, scale = fit_standardizer(features, ser['train'])
    expected_scaler = read_json(ROOT / 'data_splits/traditional_scaler.json')
    np.testing.assert_allclose(mean, expected_scaler['mean'], rtol=1e-5, atol=1e-5,
                               err_msg='Regenerated traditional feature means differ')
    np.testing.assert_allclose(scale, expected_scaler['scale'], rtol=1e-5, atol=1e-5,
                               err_msg='Regenerated traditional feature scales differ')
    same_feature_bytes = sha256(settings['features']) == config['recorded_features_file_sha256']
    if spec['strict_input_bytes'] and not same_feature_bytes:
        raise ValueError('NPZ file bytes differ. Regenerated ZIP timestamps/metadata may differ even for equivalent arrays; inspect before claiming identical input bytes.')
    for name, expected in config['recorded_backbone_files_sha256'].items():
        if sha256(Path(settings['model_dir']) / name) != expected:
            raise ValueError('Pretrained backbone file differs: ' + name)
    return {'manifest_and_saved_splits_match': True, 'training_scaler_matches_within_tolerance': True,
            'features_file_byte_hash_matches': same_feature_bytes,
            'backbone_hashes_match': True,
            'note': 'Matching scaler statistics alone does not establish elementwise equality of all regenerated features. Use the original feature cache and --strict-input-bytes for exact recorded input bytes.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--features', type=Path)
    parser.add_argument('--wav-root', type=Path)
    parser.add_argument('--model-dir', type=Path)
    parser.add_argument('--manifest', type=Path, default=ROOT / 'data_splits/manifest.csv')
    parser.add_argument('--out-root', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--gpu', default='0', help='One selected physical GPU; choose an available card.')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--strict-input-bytes', action='store_true')
    parser.add_argument('--plan-only', action='store_true', help='Print exact jobs; no files, imports of torch, or training.')
    parser.add_argument('--_worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args._worker:
        spec = read_json(args._worker)
        provenance = preflight(spec)
        path = Path(spec['out_dir']).parent.parent / 'preflight' / (spec['name'] + '.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(provenance, indent=2) + '\n')
        from run_fixed_sat_verification import run_child
        run_child(spec)
        return 0
    for name in ['config', 'features', 'wav_root', 'model_dir', 'out_root']:
        if getattr(args, name) is None:
            parser.error('Missing required option --' + name.replace('_', '-'))
    if not args.gpu or ',' in args.gpu:
        parser.error('--gpu selects one physical GPU at a time')
    plan = make_plan(args)
    if args.plan_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    if args.out_root.exists():
        raise FileExistsError('Choose a new output root; old records are never overwritten.')
    for path in [args.manifest, args.features]:
        if not path.is_file():
            raise FileNotFoundError(path)
    args.out_root.mkdir(parents=True)
    (args.out_root / 'launch_plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
    for spec in plan['jobs']:
        spec_path = args.out_root / 'job_specs' / (spec['name'] + '.json')
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + '\n')
        env = dict(os.environ)
        env.update(PYTHONHASHSEED='0', CUBLAS_WORKSPACE_CONFIG=':4096:8',
                   CUDA_VISIBLE_DEVICES=spec['gpu'] if args.device == 'cuda' else '',
                   OMP_NUM_THREADS=str(spec['threads']), MKL_NUM_THREADS=str(spec['threads']))
        log = args.out_root / 'logs' / (spec['name'] + '.log')
        log.parent.mkdir(parents=True, exist_ok=True)
        print('Starting', spec['name'], 'log:', log, flush=True)
        with log.open('x', encoding='utf-8') as stream:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--_worker', str(spec_path.resolve())],
                                       cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding='utf-8', errors='replace')
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line, end='', flush=True)
            status = process.wait()
        if status:
            raise RuntimeError(f'{spec["name"]} failed with exit {status}; inspect {log}')
    print('Development training complete:', args.out_root, flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
