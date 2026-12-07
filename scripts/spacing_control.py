"""Check point spacing on frozen TU-Berlin prefixes without changing any raster."""
from argparse import ArgumentParser
import csv
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import torch

from scripts.evaluate_tu_berlin import from_svg, paired, EXPECTED
from src.prepare_sketches import CLASSES, LEVELS
from src.sketch_models import SketchClassifier, prepare, evaluate


def thin(seq, every):
    # Pen lifts belong to the last point of each stroke. Also retain the final
    # observed point of a prefix even when the stroke has not ended.
    end = np.flatnonzero(seq[:, 2])
    if not len(end) or end[-1] != len(seq)-1:
        end = np.r_[end, len(seq)-1]
    ids = []
    start = 0
    for stop in end:
        ids.extend(range(start, stop+1, every))
        if ids[-1] != stop:
            ids.append(stop)
        start = stop+1
    pos = np.cumsum(seq[:, :2], axis=0, dtype=np.float64)[ids]
    return np.column_stack((np.diff(pos, axis=0, prepend=np.zeros((1,2))),
                            seq[ids,2])).astype(np.float32)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    # Fixed before inference: the ratio of median full-sequence lengths
    # (268.5 / 55) is about five. No choice was made using accuracy.
    every = 5
    paths = {s: pq.read_table(args.data/f'{s}.parquet', columns=['svg'])['svg']
             for s in ('train','test')}
    rows = list(csv.DictReader((args.results/'manifest.csv').open()))
    records = []
    for r in rows:
        svg = paths[r['mirror_split']][int(r['row_index'])].as_py()
        assert hashlib.sha256(svg.encode()).hexdigest() == r['svg_sha256']
        rec = from_svg(svg)
        assert len(rec) == int(r['points'])
        records.append((CLASSES.index(r['label']), int(r['source_index']), rec))
    dense = prepare(records)
    images, seqs, lengths, y, sample_ids = dense
    shorter = np.zeros_like(seqs)
    new_lengths = np.zeros_like(lengths)
    for i in range(len(records)):
        for j in range(len(LEVELS)):
            a = seqs[i,j,:lengths[i,j]]
            b = thin(a, every)
            assert sum(a[:,2]) == sum(b[:,2])
            assert np.allclose(a[:,:2].sum(axis=0), b[:,:2].sum(axis=0), atol=1e-5)
            new_lengths[i,j] = len(b)
            shorter[i,j,:len(b)] = b
    edited = images, shorter, new_lengths, y, sample_ids
    assert edited[0] is dense[0]
    ckpt = args.original/'development'/'cnn_gru.pt'
    with ckpt.open('rb') as f:
        h = hashlib.file_digest(f,'sha256').hexdigest()
    f = json.loads((args.original/'test'/'frozen_checkpoints.json').read_text())
    assert h == f['sha256']['cnn_gru']
    state = torch.load(ckpt,map_location='cpu',weights_only=True)
    model = SketchClassifier(use_gru=True).to(memory_format=torch.channels_last)
    model.load_state_dict(state['state_dict'])
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    dense_metrics, dense_pred = evaluate(model,dense,SimpleNamespace(batch_size=64),
                                         torch.device('cpu'),record=True)
    short_metrics, short_pred = evaluate(model,edited,SimpleNamespace(batch_size=64),
                                         torch.device('cpu'),record=True)
    original = list(csv.DictReader((args.results/'cnn_gru_predictions.csv').open()))
    for r in original:
        r['source_index'] = int(r['source_index'])
        r['completion'] = int(r['completion'])
    assert original == dense_pred
    payload = {
       'test': 'Fixed RGB-free grayscale raster, labels, SVG prefixes and weights; change only GRU input spacing',
       'retain_every': every, 'weighted_pretrained_sha256': h, 'n_sketches': len(records),
       'dense_median_points': {str(k):float(np.median(lengths[:,j])) for j,k in enumerate(LEVELS)},
       'thinned_median_points': {str(k):float(np.median(new_lengths[:,j])) for j,k in enumerate(LEVELS)},
       'dense': dense_metrics, 'thinned': short_metrics,
       'paired_thinned_minus_dense': paired({'cnn':dense_pred, 'cnn_gru':short_pred}, EXPECTED)
    }
    args.output.write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(payload,indent=2))

if __name__=='__main__':
    main()
