"""Train comparable CNN and CNN+GRU models on the official Quick, Draw! splits.

Example:
  python -m scripts.train_sketch_models --data data/quickdraw --manifest data/quickdraw_manifest.csv \
      --output rerun-training --download

The optional downloader fetches only Google's official Sketch-RNN files.
Use only trusted archives: Google's stroke arrays require NumPy's pickle loader.
"""
import argparse
import csv
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import numpy as np
import torch
from torch import nn

from src.prepare_sketches import CLASSES, LEVELS, valid
from src.sketch_models import SketchClassifier, batch, evaluate, prepare


def read_manifest(path, train_n, valid_n):
    groups = defaultdict(list)
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            groups[row['split'], row['category']].append(int(row['source_index']))
    for split, limit in [('train', train_n), ('valid', valid_n)]:
        for name in CLASSES:
            ids = groups[split, name][:limit]
            if len(ids) != limit or len(set(ids)) != limit or min(ids) < 0:
                raise ValueError(f'Missing, repeated or invalid manifest IDs: {split}/{name}')
            groups[split, name] = ids
    return groups


def load_data(args):
    groups = read_manifest(args.manifest, args.train_per_class, args.valid_per_class)
    drawings = {'train': [], 'valid': []}
    for label, name in enumerate(CLASSES):
        path = args.data / f'{name}.npz'
        if not path.exists() and args.download:
            args.data.mkdir(parents=True, exist_ok=True)
            url = f'https://storage.googleapis.com/quickdraw_dataset/sketchrnn/{name}.npz'
            temp = path.with_suffix('.part')
            with urlopen(url, timeout=60) as response, temp.open('wb') as stream:
                copyfileobj(response, stream)
            temp.replace(path)
        with np.load(path, allow_pickle=True, encoding='latin1') as archive:
            for split in drawings:
                raw = archive[split]
                for idx in groups[split, name]:
                    stroke = raw[idx]
                    if not valid(stroke):
                        raise ValueError(f'Invalid sketch in manifest: {split}/{name}/{idx}')
                    drawings[split].append((label, idx, stroke))
        print(f'Loaded {name}', flush=True)
    return drawings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/quickdraw'))
    p.add_argument('--manifest', type=Path, default=Path('data/quickdraw_manifest.csv'))
    p.add_argument('--output', type=Path, default=Path('rerun-training'))
    p.add_argument('--train-per-class', type=int, default=1000)
    p.add_argument('--valid-per-class', type=int, default=200)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--learning-rate', type=float, default=0.001)
    p.add_argument('--seed', type=int, default=360)
    p.add_argument('--threads', type=int, default=5)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--download', action='store_true')
    args = p.parse_args()
    if min(args.train_per_class, args.valid_per_class, args.epochs, args.batch_size, args.threads) < 1:
        p.error('Counts, epochs, batch size and threads must be positive.')
    if args.output.exists() and any(args.output.iterdir()):
        p.error('Choose an empty output directory so earlier run files stay intact.')
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                          if args.device == 'auto' else args.device)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(args.seed)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = False
    config = {'torch': str(torch.__version__), 'device': str(device),
              'numpy': np.__version__, 'seed': args.seed,
              'train_originals': args.train_per_class * len(CLASSES),
              'validation_originals': args.valid_per_class * len(CLASSES),
              'train_per_class': args.train_per_class,
              'valid_per_class': args.valid_per_class, 'epochs': args.epochs,
              'batch_size': args.batch_size, 'learning_rate': args.learning_rate,
              'optimizer': 'Adam', 'levels': LEVELS, 'classes': CLASSES}
    (args.output / 'run_config.json').write_text(json.dumps(config, indent=2) + '\n')
    raw = load_data(args)
    train = prepare(raw.pop('train'))
    val = prepare(raw.pop('valid'))
    print(f'Cached {len(train[3])} training and {len(val[3])} validation drawings', flush=True)

    models, optimizers = {}, {}
    for key in ['cnn', 'cnn_gru']:
        torch.manual_seed(args.seed)
        model = SketchClassifier(use_gru=(key == 'cnn_gru')).to(
            device=device, memory_format=torch.channels_last)
        models[key] = model
        optimizers[key] = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    counts = {key: sum(p.numel() for p in net.parameters()) for key, net in models.items()}
    best = {}
    n = len(train[3])
    init_levels = np.arange(n) % len(LEVELS)
    rng = np.random.default_rng(args.seed)
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(n)
        views = (init_levels + epoch - 1) % len(LEVELS)
        for key, model in models.items():
            started = time.perf_counter()
            model.train()
            opt, loss_sum = optimizers[key], 0.0
            for start in range(0, n, args.batch_size):
                ids = order[start:start + args.batch_size]
                inputs, targets = batch(train, ids, views[ids], device, model.use_gru)
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(*inputs), targets)
                loss.backward()
                opt.step()
                loss_sum += loss.item() * len(ids)
            levels, _ = evaluate(model, val, args, device)
            mean_top1 = float(np.mean([r['top1_pct'] for r in levels]))
            entry = {'model': key, 'epoch': epoch, 'train_loss': loss_sum / n,
                     'mean_val_top1_pct': mean_top1, 'levels': levels,
                     'elapsed_seconds': round(time.perf_counter() - started, 2)}
            with (args.output / 'history.jsonl').open('a') as log:
                print(json.dumps(entry), file=log)
            if key not in best or mean_top1 > best[key]['mean_val_top1_pct']:
                best[key] = entry
                torch.save({'model': key, 'state_dict': model.state_dict(),
                            'classes': CLASSES, 'epoch': epoch}, args.output / f'{key}.pt')
            print(f'Epoch {epoch}/{args.epochs} {key}: loss {loss_sum/n:.4f}, '
                  f'mean val top-1 {mean_top1:.2f}%, '
                  f'{entry["elapsed_seconds"]:.1f} s', flush=True)

    for key, model in models.items():
        checkpoint = torch.load(args.output / f'{key}.pt', map_location=device,
                                weights_only=True)
        model.load_state_dict(checkpoint['state_dict'])
        levels, predictions = evaluate(model, val, args, device, record=True)
        best[key]['levels'] = levels
        with (args.output / f'{key}_predictions.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
            writer.writeheader()
            writer.writerows(predictions)
    (args.output / 'metrics.json').write_text(
        json.dumps({'config': config, 'parameters': counts, 'best': best}, indent=2) + '\n')
    print(f'Results written to {args.output}', flush=True)


if __name__ == '__main__':
    main()
