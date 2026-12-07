"""Evaluate frozen APS360 checkpoints on previously unused Quick, Draw! data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from collections import Counter

import numpy as np
import torch

from src.prepare_sketches import CLASSES, LEVELS, valid, format_prefix
from src.sketch_models import SketchClassifier, prepare, evaluate


def digest(stroke):
    return hashlib.sha256(np.ascontiguousarray(stroke, dtype='<f8').tobytes()).digest()


def load_test(data, manifest, per_class, seed):
    """Screen test rows, rejecting exact coordinate duplicates of development."""
    groups = {}
    with manifest.open(newline='') as f:
        for row in csv.DictReader(f):
            groups.setdefault((row['category'], row['split']), []).append(
                int(row['source_index']))
    development = set()
    for name in CLASSES:
        with np.load(data / f'{name}.npz', allow_pickle=True, encoding='latin1') as arc:
            for split in ('train', 'valid'):
                pool = arc[split]
                development.update(digest(pool[i])
                                   for i in groups.get((name, split), []))
    records, discarded = [], Counter()
    rng = np.random.default_rng(seed)
    for label, name in enumerate(CLASSES):
        with np.load(data / f'{name}.npz', allow_pickle=True, encoding='latin1') as arc:
            pool = arc['test']
            count = 0
            for i in rng.permutation(len(pool)):
                row = pool[i]
                if not valid(row):
                    discarded['invalid'] += 1
                    continue
                if digest(row) in development:
                    discarded['exact_development_duplicate'] += 1
                    continue
                records.append((label, int(i), row))
                count += 1
                if count == per_class:
                    break
            if count != per_class:
                raise ValueError(f'Insufficient test rows in {name}')
    return records, dict(discarded)


def pred_map(rows):
    return {(r['label'], r['source_index'], r['completion']):
            (r['top1'], r['top2'], r['top3']) for r in rows}


def paired_gaps(a, b):
    """Resample original drawings within each class, paired across conditions."""
    rng = np.random.default_rng(548)
    keys = sorted({(name, i) for name, i, _ in a})
    labs = np.array([name for name, _ in keys])
    values = np.array([[int(b[name, i, lev][0] == name) -
                        int(a[name, i, lev][0] == name)
                        for lev in LEVELS] for name, i in keys], dtype=np.int8)
    boot = np.zeros((2000, len(LEVELS)))
    for name in CLASSES:
        rows = values[labs == name]
        ids = rng.integers(len(rows), size=(len(boot), len(rows)))
        boot += rows[ids].sum(axis=1)
    boot *= 100. / len(values)
    return {'per_level': [
        {'completion': lev, 'delta': float(values[:, j].mean() * 100),
         'interval': np.quantile(boot[:, j], [.025, .975]).tolist()}
        for j, lev in enumerate(LEVELS)],
        'mean_delta': float(values.mean() * 100),
        'mean_interval': np.quantile(boot.mean(axis=1), [.025, .975]).tolist()}


def pick_examples(records, a, b, output):
    lookup = {(CLASSES[label], i): stroke for label, i, stroke in records}
    at_half = sorted(k for k in a if k[-1] == 50)
    gain = next((k for k in at_half if a[k][0] != k[0] == b[k][0]
                 and b[k[0], k[1], 25][0] != k[0]), None)
    loss = next((k for k in at_half if b[k][0] != k[0] == a[k][0]
                 and b[k[0], k[1], 25][0] != k[0]
                 and b[k[0], k[1], 100][0] != k[0]
                 and (gain is None or k[0] != gain[0])), None)
    cases = []
    for key in (gain, loss):
        if key is None:
            continue
        # The figure builder numbers saved cases by their position in this list.
        idx = len(cases)
        name, row, _ = key
        item = {'name': name, 'test_index': row, 'views': {}}
        for level in (25, 50, 100):
            image, _ = format_prefix(lookup[name, row], level)
            image.save(output / f'case_{idx}_{level}.png')
            item['views'][level] = {'cnn': a[name, row, level],
                                    'cnn_gru': b[name, row, level]}
        cases.append(item)
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--development', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--per-class', type=int, default=500)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    dev = json.loads((args.development / 'metrics.json').read_text())
    device = torch.device('cpu')
    models = {}
    weights_hash = {}
    for name in ('cnn', 'cnn_gru'):
        path = args.development / f'{name}.pt'
        state = torch.load(path, map_location=device, weights_only=True)
        if state['epoch'] != dev['best'][name]['epoch'] or tuple(state['classes']) != CLASSES:
            raise ValueError('Checkpoint and validation metadata disagree.')
        model = SketchClassifier(name == 'cnn_gru').to(memory_format=torch.channels_last)
        model.load_state_dict(state['state_dict'])
        models[name] = model
        with path.open('rb') as f:
            weights_hash[name] = hashlib.file_digest(f, 'sha256').hexdigest()
    (args.output / 'frozen_checkpoints.json').write_text(json.dumps({
        'development': dev['config'], 'selection': 'best mean validation top-1',
        'epochs': {k: dev['best'][k]['epoch'] for k in models},
        'sha256': weights_hash}, indent=2) + '\n')
    records, excluded = load_test(args.data, args.manifest, args.per_class, 2026)
    print(f'Test: {len(records)} original drawings; skipped {excluded}', flush=True)
    with (args.output / 'test_manifest.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['category', 'split', 'source_index'])
        w.writerows((CLASSES[c], 'test', i) for c, i, _ in records)

    cache = prepare(records)
    opts = SimpleNamespace(batch_size=64)
    results, preds = {}, {}
    for name, model in models.items():
        results[name], rows = evaluate(model, cache, opts, device, record=True)
        preds[name] = pred_map(rows)
        with (args.output / f'{name}_test_predictions.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(name, [(r['top1_pct'], r['top3_pct']) for r in results[name]], flush=True)

    a, b = preds['cnn'], preds['cnn_gru']
    assert a.keys() == b.keys()
    cases = pick_examples(records, a, b, args.output)
    gaps = paired_gaps(a, b)
    by_class = []
    for name in CLASSES:
        per = {m: {k[1]: v[0] for k, v in q.items() if k[0] == name and k[-1] == 25}
               for m, q in preds.items()}
        by_class.append({
            'class': name,
            **{m: sum(x == name for x in guesses.values()) / len(guesses) * 100
               for m, guesses in per.items()},
            'common_gru_errors': Counter(x for x in per['cnn_gru'].values()
                                         if x != name).most_common(2),
        })

    # Post-training perturbation: keep pixels, length, and the multiset of
    # movement/pen state tuples unchanged. Leave the initial row fixed.
    rng = np.random.default_rng(914)
    seqs, lengths = cache[1], cache[2]
    for i in range(len(records)):
        for j in range(len(LEVELS)):
            n = int(lengths[i, j])
            seqs[i, j, 1:n] = seqs[i, j, rng.permutation(np.arange(1, n))]
    results['cnn_gru_shuffled'], _ = evaluate(models['cnn_gru'], cache, opts, device)
    print('shuffled', [r['top1_pct'] for r in results['cnn_gru_shuffled']], flush=True)
    (args.output / 'test_metrics.json').write_text(json.dumps({
        'test_seed': 2026, 'test_per_class': args.per_class,
        'screening_skips': excluded, 'held_out': results, 'paired_gaps': gaps,
        'qualitative_selection': (
            'First by class and row index among 50% improvements after a 25% '
            'error; then the first different-class 50% regression where the '
            'GRU was also wrong at 25% and 100%.'),
        'cases': cases, 'top1_at_25_by_class': by_class,
        'shuffling_seed': 914, 'bootstrap_seed': 548, 'bootstrap_replicates': 2000,
    }, indent=2) + '\n')


if __name__ == '__main__':
    main()
