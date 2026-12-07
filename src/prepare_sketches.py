"""Screen strokes and render the observed portion of each sketch."""
import numpy as np
from PIL import Image, ImageDraw

CLASSES = ('airplane', 'apple', 'bicycle', 'car', 'cat',
           'dog', 'fish', 'flower', 'house', 'tree')
LEVELS = (25, 50, 75, 100)


def valid(stroke):
    return (
        stroke.ndim == 2 and stroke.shape[1] == 3 and len(stroke) >= 4
        and np.isfinite(stroke).all()
        and ((stroke[:, 2] == 0) | (stroke[:, 2] == 1)).all()
        and np.any((stroke[:-1, 2] == 0) & (stroke[1:, :2] != 0).any(axis=1))
    )


def format_prefix(stroke, percent):
    """Make one matching grayscale image and (dx, dy, pen-lift) sequence."""
    n = max(1, len(stroke) * percent // 100)
    observed = stroke[:n]
    points = np.cumsum(observed[:, :2], axis=0, dtype=np.float32)
    lo, hi = points.min(axis=0), points.max(axis=0)
    span = max(float((hi - lo).max()), 1.0)
    xy = (points - (lo + hi) / 2) * (55.0 / span) + 31.5
    deltas = np.diff(xy, axis=0, prepend=xy[:1]) / 63
    sequence = np.column_stack((deltas, observed[:, 2])).astype(np.float32)
    image = Image.new('L', (64, 64), 255)
    draw = ImageDraw.Draw(image)
    pixels = [tuple(map(int, row)) for row in np.rint(xy)]
    for i, point in enumerate(pixels):
        draw.point(point, fill=0)
        if i and observed[i - 1, 2] == 0:
            draw.line((pixels[i - 1], point), fill=0, width=2)
    return image, sequence
