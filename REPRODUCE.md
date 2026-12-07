# Reproduce the final report

From the repository root, use a Python 3.12 virtual environment and install the CPU build of PyTorch with the other dependencies:

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Quick, Draw!

The training command downloads the ten official Sketch-RNN archives if needed. Use only the trusted official archives because their NumPy object arrays require pickle support. Use a new output directory on each rerun. Despite its filename, [pilot_manifest.csv](pilot_manifest.csv) contains the source indices used by final training and validation.

```sh
python train_sketch_models.py --download --data quickdraw --device cpu \
  --output rerun-final/development --train-per-class 2000 \
  --valid-per-class 300 --epochs 12 --seed 361

python evaluate_final.py --data quickdraw --manifest pilot_manifest.csv \
  --development rerun-final/development --output rerun-final/test

python build_final_evidence.py --development rerun-final/development \
  --test rerun-final/test --output rerun-final/figures
```

The evaluator saves the selected checkpoint hashes, test scores, source indices, and both models' predictions. It also runs the shuffled stroke order comparison. The reported summaries are [validation metrics](final_validation_metrics.json) and [test metrics](final_test_metrics.json). This repository contains the training scripts and summaries; running training creates the checkpoint files.

## TU-Berlin

Follow the [external test instructions](TU_Berlin_External_Test.md#reproduce) to download the pinned SVG data and test the two frozen models. With the data under `data/` and the primary external test results under `rerun-tu-berlin/`, run the point spacing check:

```sh
python spacing_control.py --data data --results rerun-tu-berlin \
  --original rerun-final --output rerun-tu-berlin/spacing_control.json
```

The check verifies the SVG hashes and compares its dense input predictions with the primary run before testing sparser sequences. The [recorded output](spacing_control.json) includes all four completion levels.
