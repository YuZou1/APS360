"""CNN and CNN–GRU models, with shared batching and evaluation."""
import numpy as np
import torch
from torch import nn

from src.prepare_sketches import CLASSES, LEVELS, format_prefix


def prepare(records):
    # Cache four views per drawing; model batches read only the chosen view.
    n = len(records)
    images = np.empty((n, len(LEVELS), 64, 64), dtype=np.uint8)
    longest = max(len(stroke) for _, _, stroke in records)
    seqs = np.zeros((n, len(LEVELS), longest, 3), dtype=np.float32)
    lengths = np.empty((n, len(LEVELS)), dtype=np.int64)
    labels = np.asarray([r[0] for r in records], dtype=np.int64)
    ids = np.asarray([r[1] for r in records], dtype=np.int64)
    for i, (_, _, stroke) in enumerate(records):
        for j, level in enumerate(LEVELS):
            image, seq = format_prefix(stroke, level)
            images[i, j] = np.asarray(image)
            seqs[i, j, :len(seq)] = seq
            lengths[i, j] = len(seq)
    return images, seqs, lengths, labels, ids


class SketchClassifier(nn.Module):
    def __init__(self, use_gru=False):
        super().__init__()
        self.use_gru = use_gru
        blocks = []
        for a, b in [(1, 16), (16, 32), (32, 64)]:
            blocks += [nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
        self.cnn = nn.Sequential(*blocks)
        self.gru = nn.GRU(3, 64, batch_first=True) if use_gru else None
        self.head = nn.Sequential(nn.Linear(128 if use_gru else 64, 128),
                                  nn.ReLU(), nn.Linear(128, len(CLASSES)))

    def forward(self, image, sequence=None, lengths=None):
        features = self.cnn(image).mean(dim=(2, 3))
        if self.gru is not None:
            states, _ = self.gru(sequence)
            # With a one-way GRU, padding after this index cannot affect it.
            final = states[torch.arange(len(lengths), device=states.device), lengths - 1]
            features = torch.cat((features, final), dim=1)
        return self.head(features)


def batch(cache, ids, levels, device, use_gru):
    images, seqs, lengths, labels, _ = cache
    pixels = torch.from_numpy(images[ids, levels, None]).to(device=device, dtype=torch.float32)
    pixels = (255.0 - pixels) / 255.0
    pixels = pixels.contiguous(memory_format=torch.channels_last)
    y = torch.from_numpy(labels[ids]).to(device)
    if not use_gru:
        return (pixels,), y
    sizes = lengths[ids, levels]
    seq = torch.from_numpy(seqs[ids, levels, :int(sizes.max())]).to(device)
    return (pixels, seq, torch.from_numpy(sizes).to(device)), y


def evaluate(model, cache, args, device, record=False):
    model.eval()
    result, predictions = [], []
    n = len(cache[3])
    with torch.inference_mode():
        for level_i, level in enumerate(LEVELS):
            hit1 = hit3 = 0
            loss_sum = 0.0
            for start in range(0, n, args.batch_size):
                ids = np.arange(start, min(start + args.batch_size, n))
                inputs, y = batch(cache, ids, level_i, device, model.use_gru)
                scores = model(*inputs)
                top = scores.topk(3).indices
                hit1 += top[:, 0].eq(y).sum().item()
                hit3 += top.eq(y[:, None]).any(1).sum().item()
                loss_sum += nn.functional.cross_entropy(scores, y, reduction='sum').item()
                if record:
                    for i, true, guesses in zip(ids, y.tolist(), top.tolist()):
                        predictions.append({'label': CLASSES[true],
                                            'source_index': int(cache[4][i]),
                                            'completion': int(level),
                                            'top1': CLASSES[guesses[0]],
                                            'top2': CLASSES[guesses[1]],
                                            'top3': CLASSES[guesses[2]]})
            result.append({'completion': level, 'n': n, 'top1_correct': hit1,
                           'top3_correct': hit3, 'top1_pct': 100 * hit1 / n,
                           'top3_pct': 100 * hit3 / n, 'loss': loss_sum / n})
    return result, predictions
