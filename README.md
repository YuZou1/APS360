# Early Sketch Recognition

An APS360 project on classifying unfinished sketches from ten Quick, Draw!
categories. The baseline sees a grayscale image, and the second model also
reads the pen movements through a GRU.

## Final report results

The final run trained each model for 12 epochs on 20,000 source drawings and
used 3,000 validation drawings to select a checkpoint. The selected models
were then tested on 5,000 previously unused drawings (500 per class) from the
official test split, with each drawing presented at four completion levels.

| Points visible | CNN top-1 | CNN + GRU top-1 | CNN top-3 | CNN + GRU top-3 |
| --- | ---: | ---: | ---: | ---: |
| 25% | 48.28% | 52.36% | 77.72% | 80.42% |
| 50% | 63.28% | 68.36% | 88.30% | 91.64% |
| 75% | 74.02% | 78.68% | 93.00% | 95.20% |
| 100% | 74.74% | 82.26% | 92.54% | 95.88% |

Install the dependencies below, then run these commands from the repository
root. The first command downloads the official archives if needed. Use an
empty output directory when repeating training.

```bash
python train_sketch_models.py --download --data quickdraw --device cpu \
  --output rerun-final/development --train-per-class 2000 \
  --valid-per-class 300 --epochs 12 --seed 361

python evaluate_final.py --data quickdraw --manifest pilot_manifest.csv \
  --development rerun-final/development --output rerun-final/test

python build_final_evidence.py --development rerun-final/development \
  --test rerun-final/test --output rerun-final/figures
```

The evaluation script records the selected checkpoint hashes, the test sample
indices, and both models' predictions. It also runs the shuffled stroke order
comparison. The saved summaries are [final_test_metrics.json](final_test_metrics.json)
and [final_validation_metrics.json](final_validation_metrics.json). The
`experiment/` directory and its example inference weights are from the pilot
described below.

## External test: TU-Berlin

The final checkpoints were also evaluated on 640 independently collected
TU-Berlin sketches (80 per class across eight shared categories). At 25%
completion, the CNN reached 53.28% top-1 accuracy, versus 47.34% for CNN +
GRU, so the early improvement on Quick, Draw! did not carry over to this test.
See the [test setup, results, and reproduction commands](TU_Berlin_External_Test.md).

## Progress-report pilot

Both models were trained on 10,000 source drawings for six epochs and evaluated
on the same 2,000 validation drawings at each completion level. The pilot's
mean top-1 accuracy across the four levels was 46.41% for CNN and 49.89% for
CNN + GRU. The official test split was kept separate.

| Drawing completion | CNN top-1 | CNN + GRU top-1 |
| --- | ---: | ---: |
| 25% | 30.75% | 32.85% |
| 50% | 49.10% | 50.60% |
| 75% | 56.75% | 56.65% |
| 100% | 49.05% | 59.45% |

## Reproduce the pilot

With Python 3.12 in a virtual environment, install the CPU build of PyTorch
and the other dependencies:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python train_sketch_models.py --download --device cpu --output rerun
```

The training command fetches the ten official Sketch-RNN archives on first
run (about 124 MB). Use only trusted official archives: the NumPy object
arrays need pickle support. The included manifest records the source indices
within the official train and validation splits. The run uses the first
1,000 training and 200 validation drawings per class, batches of 64, seed 360,
cross-entropy and Adam with a learning rate of 0.001.

## Predict with the bundled weights

After downloading the official archives as above, run:

```bash
python predict_sketch.py --category airplane --index 60
python predict_sketch.py --category airplane --index 29
```

The two indices identify the validation drawings used in the progress report.
The command prints both models' top three guesses at each completion level.
If you only want inference, you can download just
[airplane.npz](https://storage.googleapis.com/quickdraw_dataset/sketchrnn/airplane.npz)
into `quickdraw/`.

## Files and sources

- `prepare_sketches.py`: sample selection and sketch rendering.
- `train_sketch_models.py`: model definitions, training, and evaluation.
- `predict_sketch.py`: inference using the included checkpoints.
- `build_experiment_evidence.py`: rebuilds the report's curves and examples
  from the recorded outputs. Run with
  `--data quickdraw --run experiment --output figures`.
- `experiment/`: configuration, checkpoints, metrics, example predictions,
  validation predictions, and training history.

Data: [Google Creative Lab, Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset),
CC BY 4.0. Stroke format: Ha and Eck,
[A Neural Representation of Sketch Drawings](https://arxiv.org/abs/1704.03477).
