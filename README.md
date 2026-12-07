# Final Report: Early Sketch Recognition Using Image and Stroke Features

Yu Zou · APS360 · [Reproduce the experiments](docs/REPRODUCE.md)

## Introduction

This project asks whether a model can guess what someone is drawing before the sketch is finished. In a drawing game with a speed bonus, two players might both get the answer right, but the one who recognizes it sooner earns more points. Guessing sooner is also harder because there are fewer clues. For example, the first quarter of the cat drawing below shows only part of the outline, while the whiskers that make it easier to recognize appear later. I wanted to see whether an AI model could learn to recognize a drawing while someone is still working on it.

Since people can start a cat drawing in different ways, a hard-coded rule like looking for whiskers will miss sketches where those lines come later or never appear. Machine learning could help by picking up patterns in the image and the stroke order to make more accurate guesses. A convolutional neural network (CNN) can learn from labelled examples which shapes tend to appear together, while a gated recurrent unit (GRU) can use the order in which the lines were drawn. To see what the movement sequence adds, I compare a CNN that sees only the image with a model that uses both a CNN and a GRU. Both rank the same ten categories and return their top three guesses for the drawing so far.

```mermaid
flowchart TD
    V["Visible points so far"] --> I["64 × 64 image"]
    V --> S["Pen movements and lifts"]
    I --> C["CNN: 64 features"]
    S --> G["GRU: 64 features"]
    C --> B["Baseline: 10 scores"]
    C --> J["Join: 128 features"]
    G --> J
    J --> M["CNN–GRU: 10 scores"]
```

*Both branches use the same visible part of the drawing. The baseline classifies the CNN features directly, while the combined model joins them with the GRU features before making a guess.*

## Background and Related Work

Tirkaz et al. [6] studied how early hand-drawn symbols could be recognized, while Bhunia et al. [1] used partial sketches to find matching photographs. Although the two tasks produce different outputs, both motivate evaluating guesses as the drawing develops. Sketch-a-Net [7] encoded stroke order in separate image channels, while Ha and Eck's Sketch-RNN [4] stored drawings as sequences of pen movements. I use that sequence format alongside the image, although Sketch-RNN used it to generate new drawings. SketchGAN [5] learned to complete and recognize sketches jointly; here, the guess is based only on the strokes the player has already drawn.

## Data Processing

Google's Quick, Draw! archives record pen movements in the order they were made, so I could build both inputs from the same drawings [3, 4]. I used ten categories: airplane, apple, bicycle, car, cat, dog, fish, flower, house, and tree. To keep the classes balanced and make the sample reproducible, I shuffled each category within its original split with seed 360 and saved the source indices, then used the first 2,000 training and 300 validation drawings per class, keeping the official test split separate. An accepted drawing had at least four points, three finite values per point, valid pen flags, and at least one nonzero segment drawn with the pen down. The middle half of the training sketches had 41 to 72 points, with a median of 55.

To make partial sketches, I kept the first 25%, 50%, 75%, or 100% of the recorded points, rounding down to a whole number, then added up the pen movements to recover the visible coordinates. Each view was centered on a 64 × 64 grayscale canvas and scaled based on the size of the visible drawing relative to the canvas. Since connecting points across a pen lift would add a line the player never drew, the renderer breaks its two-pixel lines at each lift, and the sequence marks the same breaks. The sequence keeps the (Δx, Δy) offsets in the scaled coordinates, divided by 63, along with the pen-lift flag. Both inputs use only the points visible at that stage, so the scale of an early view gives away nothing about the later strokes.

![A cat sketch at four stages, from 14 visible points to all 56 points](report_assets/drawing-progress.png)

*One cat drawing from the training split at four stages. Percentages refer to recorded points from the start of the drawing; they measure neither elapsed time nor the number of finished strokes.*

For a test from a different source, I used 640 TU-Berlin sketches [2], 80 per shared category. I left out car and flower because TU-Berlin uses narrower labels for them, but the models still predicted over all ten classes. I sampled the original SVG strokes in order, about every eight coordinate units, keeping the endpoints and pen lifts. I then applied the same four completion levels and preprocessing to the resampled points.

| Split | Per class | Total |
| --- | ---: | ---: |
| Training | 2,000 | 20,000 |
| Validation | 300 | 3,000 |
| Held-out test | 500 | 5,000 |
| TU-Berlin external test | 80 | 640 |

Each validation and test sketch contributes four views, all within the same split.

## Baseline Model and Architecture

The baseline sees only the 64 × 64 image, inverted and scaled to [0, 1], so it gives a reference for what the model can guess from the shape on the canvas. Each block uses a zero-padded 3 × 3 convolution with stride 1, ReLU, and 2 × 2 max pooling with stride 2, with the number of output channels growing from 16 to 32 to 64 across the three blocks. Global average pooling reduces the last feature maps to 64 values, which pass through a fully connected ReLU layer with 128 units to produce ten category scores. In total, the CNN has 32,906 trainable parameters.

The second model keeps the same image encoder design and adds a single unidirectional GRU with three inputs per point and 64 hidden units. Since sketches vary in length, the model takes the GRU state at the last real point, before any padding, and joins it with the 64 image features. The 128 values then pass through the same classifier design, bringing the total to 54,346 trainable parameters.

## Quantitative Results

To keep the comparison fair, both models saw the same batches of 64 and trained for 12 epochs in PyTorch, using cross-entropy loss and Adam with a learning rate of 0.001. I used seed 361 for initialization and batch order. Each drawing contributed one view per epoch, with the completion level rotating so that the models saw all four levels equally often. Mean top-1 validation accuracy across the four levels peaked at 63.93% in epoch 12 for the CNN and 69.33% in epoch 10 for CNN–GRU. These were the checkpoints I used for testing.

![Validation top-1 accuracy for both models over 12 training epochs](report_assets/validation-accuracy.png)

## Evaluation on Unseen Data

Once the checkpoints were fixed, I sampled 500 drawings per class from the official Quick, Draw! test split using seed 2026. All passed the screening rules, with no exact matches to the prepared training or validation drawings. I tested the same checkpoints on TU-Berlin without retraining or tuning.

| Dataset | Model | Metric | 25% | 50% | 75% | 100% |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Quick, Draw! | CNN | Top-1 | 48.28% | 63.28% | 74.02% | 74.74% |
| Quick, Draw! | CNN | Top-3 | 77.72% | 88.30% | 93.00% | 92.54% |
| Quick, Draw! | CNN–GRU | Top-1 | 52.36% | 68.36% | 78.68% | 82.26% |
| Quick, Draw! | CNN–GRU | Top-3 | 80.42% | 91.64% | 95.20% | 95.88% |
| TU-Berlin | CNN | Top-1 | 53.28% | 57.81% | 55.16% | 43.28% |
| TU-Berlin | CNN | Top-3 | 78.44% | 80.78% | 79.06% | 65.47% |
| TU-Berlin | CNN–GRU | Top-1 | 47.34% | 54.22% | 51.25% | 44.69% |
| TU-Berlin | CNN–GRU | Top-3 | 74.38% | 77.50% | 73.91% | 71.09% |

Top-1 counts a correct first guess; top-3 counts the correct category in the first three guesses.

On Quick, Draw!, adding the GRU raised mean top-1 accuracy from 65.08% to 70.42% (5.34 percentage points; 95% CI: 4.65–6.00, using 2,000 paired resamples within class). It gained 4.08 points at 25% (95% CI: 2.98–5.22) and 7.52 on full sketches. At 25%, restricting Quick, Draw! to the eight shared classes still gave a 4.73-point gain. On TU-Berlin, the GRU instead lagged by 5.94 points (95% CI for the drop: 2.50–9.69).

On Quick, Draw!, I shuffled the movement and pen-lift tuples after the first point, keeping the image, sequence length, and tuples unchanged. Top-1 fell from 52.36% to 45.38% at 25% and from 82.26% to 68.84% at 100%. Order mattered to the trained model, although it had not been trained on shuffled sequences.

## Qualitative Results

To see what the difference looks like on individual drawings, I sorted the test set by category and index and took the first example where CNN–GRU missed at 25% but got it right at 50%, while the CNN was wrong at 50%. I then took the first example from another category where the CNN was right at 50% and CNN–GRU was wrong at all three stages shown. The two cases show a guess the GRU helped and one it did not.

![An airplane sketch at 25%, 50%, and 100% completion](report_assets/airplane.png)

| Airplane (test index 10) | 25% | 50% | 100% |
| --- | --- | --- | --- |
| CNN | **airplane** | car | car |
| CNN–GRU | car | **airplane** | **airplane** |

![A bicycle sketch at 25%, 50%, and 100% completion](report_assets/bicycle.png)

| Bicycle (test index 47) | 25% | 50% | 100% |
| --- | --- | --- | --- |
| CNN | car | **bicycle** | **bicycle** |
| CNN–GRU | car | car | dog |

When the airplane's upper outline appears at 50%, CNN–GRU moves *airplane* to first place, while the CNN switches to *car*. The bicycle goes the other way: the CNN gets it right once the two wheels appear, but CNN–GRU guesses *car* at that stage and *dog* when the drawing is complete, even though *bicycle* stays second throughout.

## Discussion

At 25% on Quick, Draw!, CNN–GRU puts the right label in its top three 80.42% of the time, though its first guess is right only about half the time. A short list may be more useful than a single guess. The top guess is right for 80.6% of apples and 16.4% of cats; the model calls 152 of the 500 early cat sketches *apple*, when a rounded outline may be all it has.

Point spacing helps explain the drop on TU-Berlin. After resampling, its sketches had a median of 268.5 points, compared with 55 for the Quick, Draw! training set. The GRU can see the same motion as many more, smaller steps. In a follow-up on the same test sketches, I kept the visible prefixes, input images, and weights fixed, but fed the GRU every fifth point of each stroke, retaining endpoints and pen lifts. At 25%, top-1 rose from 47.34% to 57.19% (9.84 points; paired 95% CI: 6.40–13.59). The CNN also fell from 71.0% on Quick, Draw! to 43.3% on TU-Berlin for complete sketches in the same eight classes, so spacing in the GRU input cannot explain the whole drop.

Training on shuffled sequences or on complete sketches alone could test the value of stroke order and partial input, respectively. A live test could update guesses after each stroke and compare the time to the first correct answer under the game's speed bonus.

## Ethical Considerations

People with different drawing conventions or motor abilities may draw the same object in different ways, and class accuracy alone cannot show whether the model works equally well for them. Since it also has to place unfamiliar objects in one of its ten categories, the game should present its guesses as suggestions and save drawings only with the player's consent.

## Repository Guide

| Folder | Contents |
| --- | --- |
| [`src/`](src) | Sketch preprocessing and the shared CNN and CNN–GRU code |
| [`scripts/`](scripts) | Commands to prepare the data, train, evaluate, and regenerate figures |
| [`data/`](data) | The saved Quick, Draw! training and validation sample indices |
| [`results/`](results) | The recorded Quick, Draw! and TU-Berlin metrics and test protocol |
| [`docs/`](docs) | Reproduction instructions and the external test setup |
| [`report_assets/`](report_assets) | Figures shown in this report |

## References

1. Bhunia et al. (2020). [Sketch Less for More: On-the-Fly Fine-Grained Sketch-Based Image Retrieval](https://doi.org/10.1109/CVPR42600.2020.00980).
2. Eitz, Hays, and Alexa (2012). *How Do Humans Sketch Objects?* [TU-Berlin SVG dataset mirror](https://huggingface.co/datasets/kmewhort/tu-berlin-svgs).
3. Google Creative Lab (2017). [The Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset), CC BY 4.0.
4. Ha and Eck (2017). [A Neural Representation of Sketch Drawings](https://arxiv.org/abs/1704.03477).
5. Liu et al. (2019). [SketchGAN: Joint Sketch Completion and Recognition with Generative Adversarial Network](https://doi.org/10.1109/CVPR.2019.00598).
6. Tirkaz, Yanikoglu, and Sezgin (2012). [Sketched Symbol Recognition with Auto-Completion](https://doi.org/10.1016/j.patcog.2012.04.026).
7. Yu et al. (2015). [Sketch-a-Net that Beats Humans](https://doi.org/10.5244/C.29.7).
