# APS360 external sketch evaluation: TU-Berlin

The CNN and CNN–GRU checkpoints from the APS360 report were evaluated on 640
TU-Berlin sketches without retraining, tuning, or changing the original
checkpoints. All available samples from the eight exact shared classes were
used: airplane, apple, bicycle, cat, dog, fish, house, and tree (80 per class,
no exclusions). The source uses narrower labels for cars and flowers, so
those categories were left out. Predictions remained over all ten original
Quick, Draw! categories. Both partitions of the SVG mirror were used solely
as test data; their split labels do not describe this project's data usage.

## TU-Berlin results

| Visible points | CNN top-1 | CNN + GRU top-1 | CNN top-3 | CNN + GRU top-3 |
|---:|---:|---:|---:|---:|
| 25% | 53.28% | 47.34% | 78.44% | 74.38% |
| 50% | 57.81% | 54.22% | 80.78% | 77.50% |
| 75% | 55.16% | 51.25% | 79.06% | 73.91% |
| 100% | 43.28% | 44.69% | 65.47% | 71.09% |

## Quick, Draw! reference on the same eight classes

The original official test predictions were filtered to the same eight
classes (4,000 sketches), keeping all ten output labels.

| Visible points | CNN top-1 | CNN + GRU top-1 | CNN top-3 | CNN + GRU top-3 |
|---:|---:|---:|---:|---:|
| 25% | 48.90% | 53.62% | 78.15% | 82.30% |
| 50% | 62.05% | 67.97% | 87.08% | 91.53% |
| 75% | 72.03% | 77.22% | 92.03% | 94.72% |
| 100% | 70.97% | 81.50% | 91.35% | 95.95% |

On TU-Berlin, CNN–GRU trailed the CNN on first-guess accuracy at the first
three completion levels. At 25%, the CNN reached 53.28% versus 47.34% for
CNN–GRU (GRU minus CNN: −5.94 percentage points; paired bootstrap 95%
interval −9.69 to −2.50). The results show that the early advantage
observed on Quick, Draw! did not transfer to this external sample and
preprocessing protocol. Differences in drawing conventions and sequence
density are possible explanations; this comparison does not separate their
effects.

## Input preparation

The SVG geometry was read in stroke order. Each stroke was flattened and
resampled approximately every 8 SVG coordinate units, with both endpoints
retained, and a pen lift was marked at the end of each stroke. The original
APS360 preprocessing produced a 64-by-64 grayscale image and a matching
movement sequence from the first 25%, 50%, 75%, or 100% of resampled points.
Each prefix was centered and scaled independently. Completion percentages
refer to reconstructed points, not original event timestamps or elapsed
drawing time. The sample selection rules and representation were fixed
before inference. Paired intervals use 2,000 draws of original sketches
within class, keeping both models' predictions paired.

TU-Berlin source: Mathias Eitz, James Hays, and Marc Alexa, *How Do Humans
Sketch Objects?* (2012).
https://cybertron.cg.tu-berlin.de/eitz/pdf/2012_siggraph_classifysketch.pdf

SVG mirror: https://huggingface.co/datasets/kmewhort/tu-berlin-svgs
Snapshot: `8a57a3124b980bf171ddeaecb5fb2b7a39374689`.

## Reproduce

From the repository root, use the final-report reproduction commands in the
[reproduction guide](REPRODUCE.md#quick-draw) to create `rerun-final/development` and
`rerun-final/test`. If you already have the original APS360 final experiments
archive, use its extracted directory for `--original` instead. Install the
additional SVG and parquet dependencies, download the pinned data and run
the evaluation:

```sh
ref=8a57a3124b980bf171ddeaecb5fb2b7a39374689
url="https://huggingface.co/datasets/kmewhort/tu-berlin-svgs/resolve/$ref"
python -m pip install svgpathtools PyYAML pyarrow==19.0.1
mkdir -p data/tu_berlin
curl -fL "$url/data/train-00000-of-00001-2105d48cd919977d.parquet?download=true" -o data/tu_berlin/train.parquet
curl -fL "$url/data/test-00000-of-00001-b19696ebe284f686.parquet?download=true" -o data/tu_berlin/test.parquet
curl -fL "$url/README.md" -o data/tu_berlin/TUBerlin_README.md
python -m scripts.evaluate_tu_berlin --data data/tu_berlin --original rerun-final --output rerun-tu-berlin
```

The script writes a manifest with each sketch’s mirror location and SVG hash,
and predictions for all four views. The recorded [metrics](../results/tu_berlin/tu_berlin_metrics.json)
and [protocol](../results/tu_berlin/tu_berlin_protocol.json) describe the reported run. The dataset
is not redistributed here.
