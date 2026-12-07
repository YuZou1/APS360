# Reproduce the final report

From the repository root, use a Python 3.12 virtual environment and install the CPU build of PyTorch with the other dependencies:

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Quick, Draw!

The training command downloads the ten official Sketch-RNN archives if needed. Use only the trusted official archives because their NumPy object arrays require pickle support. Use a new output directory on each rerun. The [Quick, Draw! manifest](../data/quickdraw_manifest.csv) contains the saved training and validation indices.

```sh
python -m scripts.train_sketch_models --download --data data/quickdraw --device cpu \
  --output rerun-final/development --train-per-class 2000 \
  --valid-per-class 300 --epochs 12 --seed 361

python -m scripts.evaluate_final --data data/quickdraw --manifest data/quickdraw_manifest.csv \
  --development rerun-final/development --output rerun-final/test

python -m scripts.build_final_evidence --development rerun-final/development \
  --test rerun-final/test --output rerun-final/figures
```

The evaluator saves the selected checkpoint hashes, test scores, source indices, and both models' predictions. It also runs the shuffled stroke order comparison. The reported summaries are [validation metrics](../results/quickdraw/final_validation_metrics.json) and [test metrics](../results/quickdraw/final_test_metrics.json). This repository contains the training scripts and summaries; running training creates the checkpoint files.

### Figure 2: drawing progress

Once the Quick, Draw! archives have been downloaded, generate the four cat sketches shown in Figure 2:

```sh
python -m scripts.prepare_sketches data/quickdraw rerun-final/prep
```

The output includes `cat_25.png`, `cat_50.png`, `cat_75.png`, and `cat_100.png`, plus the source sketch index in `example.txt`. The command also regenerates the sampling manifest in the output directory; it does not replace the repository's saved manifest.

## TU-Berlin

Follow the [external test instructions](TU_Berlin_External_Test.md#reproduce) to download the pinned SVG data and test the two frozen models. With the data under `data/tu_berlin/` and the primary external test results under `rerun-tu-berlin/`, run the point spacing check:

```sh
python -m scripts.spacing_control --data data/tu_berlin --results rerun-tu-berlin \
  --original rerun-final --output rerun-tu-berlin/spacing_control.json
```

The check verifies the SVG hashes and compares its dense input predictions with the primary run before testing sparser sequences. The [recorded output](../results/tu_berlin/spacing_control.json) includes all four completion levels.
