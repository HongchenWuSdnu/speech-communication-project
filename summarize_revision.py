import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from ser_revision.common import write_csv, write_json


def summarize(run_dir, out_dir, allow_synthetic=False):
    root, output = Path(run_dir), Path(out_dir)
    config = json.loads((root / 'run_config.json').read_text())
    if config['args'].get('development_only'):
        raise ValueError('Development validation scores are not final test results; use the development summary.csv.')
    if config['args']['synthetic_test_only'] and not allow_synthetic:
        raise ValueError('These are synthetic workflow tests, not publishable research results.')
    expected = {(name, seed) for name in config['args']['experiments'] for seed in config['args']['seeds']}
    items = {}
    for path in root.glob('seed*/*/results.json'):
        item = json.loads(path.read_text())
        key = (item['experiment'], item['seed'])
        if key in items:
            raise ValueError('Duplicate experiment/seed result.')
        if item['metric_units'] != 'fraction' or item['test_evaluations'] != 1:
            raise ValueError('Incompatible units or evaluation protocol.')
        items[key] = item
    if set(items) != expected:
        raise ValueError(f'Incomplete or unexpected run set: missing={expected - set(items)}, extra={set(items) - expected}')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Choose a new empty summary directory.')
    output.mkdir(parents=True, exist_ok=True)
    table = []
    for name in config['args']['experiments']:
        runs = [items[(name, seed)] for seed in config['args']['seeds']]
        row = {'experiment': name, 'ser_seed_count': len(runs)}
        for metric in ['acc', 'uar', 'macro_f1']:
            values = np.asarray([r['test'][metric] for r in runs]) * 100
            row[f'emotion_{metric}_mean_pct'] = float(values.mean())
            row[f'emotion_{metric}_std_pct'] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        for head in ['linear', 'mlp']:
            values = [r.get('probes', {}).get('aggregated_by_head', {}).get(head, {}).get('uar_mean') for r in runs]
            if all(v is not None for v in values):
                values = np.asarray(values) * 100
                row[f'probe_{head}_uar_mean_pct'] = float(values.mean())
                row[f'probe_{head}_uar_std_over_ser_seeds_pct'] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            else:
                row[f'probe_{head}_uar_mean_pct'] = None
                row[f'probe_{head}_uar_std_over_ser_seeds_pct'] = None
        row['sat_best_selected_before_adversarial_training_count'] = sum(r['sat_enabled'] and not r['best_checkpoint_saw_nonzero_adversarial_signal'] for r in runs)
        table.append(row)
    write_csv(output / 'summary_percent.csv', table, list(table[0]))
    write_json(output / 'summary_notes.json', {
        'synthetic_test_only': config['args']['synthetic_test_only'],
        'ser_aggregation': 'Mean and sample SD across independent training seeds on the same fixed speaker split; SD=0 for one seed does not mean known uncertainty.',
        'probe_aggregation': 'First average each head over its probe initialization seeds within one SER model, then summarize over SER training seeds. Head types remain separate.',
        'speaker_probe_scope': 'Training identities only, with separate probe train/val/test utterances. Lower UAR means lower decodability for these probes; chance is 1/number of actual train identities.',
        'test_history': config['args']['test_history'],
        'statistics': 'No significance or equivalence claim is inferred from this descriptive summary.',
    })
    print(json.dumps(table, ensure_ascii=False, indent=2))
    return table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Summarize completed revision runs with explicit units and paired seed sets.')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--allow-synthetic', action='store_true')
    args = parser.parse_args()
    summarize(args.run_dir, args.out_dir, args.allow_synthetic)
