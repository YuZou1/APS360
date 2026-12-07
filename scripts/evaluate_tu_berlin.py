"""Test the frozen APS360 checkpoints on the ordered TU-Berlin SVG mirror."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pyarrow.parquet as pq
from svgpathtools import parse_path
import torch
import yaml

from src.prepare_sketches import CLASSES, LEVELS, valid
from src.sketch_models import SketchClassifier, evaluate, prepare

SOURCE = 'kmewhort/tu-berlin-svgs'
REVISION = '8a57a3124b980bf171ddeaecb5fb2b7a39374689'
# Set before scoring; measured in the geometry's original SVG coordinates.
SVG_STEP = 8.0
BEZIER_SAMPLES = 33
EXPECTED = ('airplane', 'apple', 'bicycle', 'cat', 'dog', 'fish', 'house', 'tree')
MODELS = ('cnn', 'cnn_gru')


def sha256(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def from_svg(xml):
    """Resample strokes in document order and store deltas and pen lifts."""
    root = ET.fromstring(xml)
    nodes = list(root.iter())
    if any(n.get('transform') or n.tag.split('}')[-1] not in ('svg', 'g', 'path')
           for n in nodes):
        raise ValueError('Unexpected transformed or nonpath shape in this snapshot.')
    strokes = []
    t = np.linspace(0, 1, BEZIER_SAMPLES)
    for node in nodes:
        if node.tag.split('}')[-1] != 'path':
            continue
        for path in parse_path(node.attrib['d']).continuous_subpaths():
            if not len(path):
                continue
            complex_xy = np.concatenate([np.asarray(segment.point(t))[:-1]
                                         for segment in path] + [np.asarray([path.end])])
            xy = np.column_stack((complex_xy.real, complex_xy.imag))
            distances = np.hypot(*(np.diff(xy, axis=0).T))
            preserve = np.r_[True, distances > 1e-10]
            xy = xy[preserve]
            length = np.r_[0.0, np.cumsum(distances[distances > 1e-10])]
            # Keep both stroke endpoints. Interpolate only within each stroke.
            if length[-1] > 0:
                u = np.r_[np.arange(0.0, length[-1], SVG_STEP), length[-1]]
                xy = np.column_stack([np.interp(u, length, xy[:, j]) for j in range(2)])
            pen = np.zeros(len(xy))
            pen[-1] = 1
            strokes.append(np.column_stack((xy, pen)))
    if not strokes:
        return np.empty((0, 3), dtype=np.float32)
    out = np.concatenate(strokes).astype(np.float32)
    out[:, :2] = np.diff(out[:, :2], axis=0, prepend=np.zeros((1, 2), dtype=np.float32))
    return out


def metrics(rows_by_model, classes):
    res = {}
    for name, rows in rows_by_model.items():
        res[name] = {}
        for level in LEVELS:
            selected = [r for r in rows if r['completion'] == level and r['label'] in classes]
            top1 = sum(r['top1'] == r['label'] for r in selected)
            top3 = sum(r['label'] in (r['top1'], r['top2'], r['top3']) for r in selected)
            res[name][level] = dict(n=len(selected), top1=top1, top3=top3,
                                    top1_pct=100*top1/len(selected),
                                    top3_pct=100*top3/len(selected))
    return res


def paired(rows, class_names):
    """Percentile paired bootstrap; resample original sketches within category."""
    predictions = {
        m: {(r['label'], r['source_index'], r['completion']): r for r in a}
        for m, a in rows.items()
    }
    assert predictions['cnn'].keys() == predictions['cnn_gru'].keys()
    rng = np.random.default_rng(548)
    boot = np.zeros((2000, len(LEVELS), 2))
    actual = np.zeros((len(LEVELS), 2))
    total = 0
    for name in class_names:
        ids = sorted({i for label, i, _ in predictions['cnn'] if label == name})
        a = np.empty((len(ids), len(LEVELS), 2), dtype=np.int16)
        for j, i in enumerate(ids):
            for k, level in enumerate(LEVELS):
                for sign, model in ((-1, 'cnn'), (1, 'cnn_gru')):
                    r = predictions[model][name, i, level]
                    q = int(r['top1'] == name), int(name in (r['top1'], r['top2'], r['top3']))
                    if sign == -1:
                        a[j, k] = -np.asarray(q)
                    else:
                        a[j, k] += np.asarray(q)
        boot += a[rng.integers(len(ids), size=(len(boot), len(ids)))].sum(axis=1)
        actual += a.sum(axis=0)
        total += len(ids)
    boot *= 100/total
    actual *= 100/total
    return {
        str(stage): {metric: {'delta_pp': float(e[j]), 'ci95_pp': np.quantile(b[:, j], [.025,.975]).tolist()}
                     for j, metric in enumerate(('top1', 'top3'))}
        for stage, e, b in [(level, actual[i], boot[:, i]) for i, level in enumerate(LEVELS)]
                           + [('mean', actual.mean(axis=0), boot.mean(axis=1))]
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True,
                        help='folder with downloaded train.parquet, test.parquet and TUBerlin_README.md')
    parser.add_argument('--original', type=Path, required=True,
                        help='the extracted APS360_Sketch_Final_Experiments.zip')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ds_readme = args.data / 'TUBerlin_README.md'
    info = yaml.safe_load(ds_readme.read_text().split('---', 2)[1])['dataset_info']
    labels = {int(k): v for k, v in info['features'][0]['dtype']['class_label']['names'].items()}
    assert tuple(c for c in CLASSES if c in labels.values()) == EXPECTED
    frozen = json.loads((args.original / 'test/frozen_checkpoints.json').read_text())
    datafiles = [args.data / f'{key}.parquet' for key in ('train', 'test')]
    protocol = {
        'dataset_mirror': SOURCE, 'revision': REVISION,
        'inputs_sha256': {p.name: sha256(p) for p in [*datafiles, ds_readme]},
        'sampling_rule': 'All independently collected sketches in the exact shared classes from both mirror partitions; no external examples used for training or tuning.',
        'included_classes': EXPECTED, 'model_output_labels': CLASSES,
        'levels_percent_of_resampled_points': LEVELS, 'svg_step_raw_units': SVG_STEP,
        'points_per_bezier_segment_for_arc_length_approximation': BEZIER_SAMPLES,
        'model_weights_sha256': frozen['sha256'], 'original_epochs': frozen['epochs'],
        'bootstrap_replicates': 2000, 'bootstrap_seed': 548,
    }
    for c in MODELS:
        if sha256(args.original / 'development' / f'{c}.pt') != frozen['sha256'][c]:
            raise ValueError(f'Model hash mismatch: {c}')
    (args.output / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')

    records, manifest = [], []
    seen = set()
    invalid = []
    for p in datafiles:
        tab = pq.read_table(p, columns=['label','svg'])
        for i, (integer_label, svg) in enumerate(zip(tab['label'].to_pylist(), tab['svg'].to_pylist(), strict=True)):
            label = labels[integer_label]
            if label not in EXPECTED:
                continue
            h = hashlib.sha256(svg.encode('utf-8')).hexdigest()
            if h in seen:
                invalid.append({'mirror_split':p.stem, 'row_index':i, 'label':label, 'reason':'duplicate SVG'})
                continue
            seen.add(h)
            seq = from_svg(svg)
            if not valid(seq):
                invalid.append({'mirror_split':p.stem, 'row_index':i, 'label':label, 'reason':'invalid sequence'})
                continue
            records.append((CLASSES.index(label), len(records), seq))
            manifest.append({'source_index':len(records)-1,'mirror_split':p.stem,
                             'row_index':i,'label':label,'svg_sha256':h,'points':len(seq)})
    if not records:
        raise ValueError('The selected SVG records yielded no valid sketches.')
    save_csv(args.output / 'manifest.csv', manifest)
    print('Selection:', dict(Counter(x['label'] for x in manifest)), 'exclusions:', invalid, flush=True)

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cache = prepare(records)
    rows = {}
    for c in MODELS:
        model = SketchClassifier(use_gru=c == 'cnn_gru').to(memory_format=torch.channels_last)
        w = torch.load(args.original/'development'/f'{c}.pt', map_location='cpu', weights_only=True)
        assert w['epoch'] == frozen['epochs'][c] and tuple(w['classes']) == CLASSES
        model.load_state_dict(w['state_dict'])
        _, rows[c] = evaluate(model, cache, SimpleNamespace(batch_size=64),
                              torch.device('cpu'), record=True)
        save_csv(args.output / f'{c}_predictions.csv', rows[c])

    official = {}
    for c in MODELS:
        with (args.original / 'test' / f'{c}_test_predictions.csv').open(newline='') as f:
            official[c] = list(csv.DictReader(f))
        for r in official[c]:
            r['completion'] = int(r['completion'])
    report = {
        'external_sample_counts': dict(Counter(x['label'] for x in manifest)), 'exclusions': invalid,
        'resampled_points_median': float(np.median([len(s) for _,_,s in records])),
        'tu_berlin': metrics(rows, EXPECTED),
        'quick_draw_same_eight_classes': metrics(official, EXPECTED),
        'tu_berlin_gru_minus_cnn': paired(rows, EXPECTED),
        'tu_berlin_by_class': {c: metrics(rows,(c,)) for c in EXPECTED},
    }
    (args.output / 'external_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:report[k] for k in ('tu_berlin','quick_draw_same_eight_classes','tu_berlin_gru_minus_cnn')},indent=2))


if __name__ == '__main__':
    main()
