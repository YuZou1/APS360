# Final Report: Early Sketch Recognition Using Image and Stroke Features

Yu Zou · APS360 · [Reproduce the experiments](docs/REPRODUCE.md)

## Introduction

In a drawing game that awards bonus points for speed, two players can both get the answer right, but the one who recognizes the drawing first gets more points. I wanted to see how soon a model could make a correct guess when it has as little to go on as the cat sketch below: at 25%, only part of the outline is visible, and the whiskers appear later. Another player might draw the ears or whiskers first, so the model cannot count on seeing the same clue early in every sketch.

That variety is why I used deep learning: a convolutional neural network (CNN) can learn from labelled examples which shapes tend to appear together, while a gated recurrent unit (GRU) can use the order in which the lines were drawn. To see whether the movement sequence helps, I compare a CNN that sees only the image with a CNN–GRU that also reads the pen movements, and at each stage both models rank the same ten categories and return their top three guesses.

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

Google's Quick, Draw! archives record pen movements in the order they were made, so I could build both inputs from the same drawings [3, 4]. I used ten categories: airplane, apple, bicycle, car, cat, dog, fish, flower, house, and tree. To keep the classes balanced and make the sample reproducible, I shuffled each category within its original split with seed 360 and saved the source indices, then used the first 2,000 training and 300 validation drawings per class, keeping the official test split separate. I screened out malformed records and kept drawings with at least four points and a visible line. The middle half of the training sketches had 41 to 72 points, with a median of 55.

To simulate an unfinished sketch, I kept the first 25%, 50%, 75%, or 100% of the recorded points and used them to make a 64 × 64 grayscale image and a matching sequence of pen movements. I kept the breaks between strokes and scaled each view using only the points visible at that stage, so later strokes could not affect either input.

![A cat sketch at four stages, from 14 visible points to all 56 points](report_assets/drawing-progress.png)

*One cat drawing from the training split at four stages. Percentages refer to recorded points from the start of the drawing; they measure neither elapsed time nor the number of finished strokes.*

To check whether the models could generalize beyond Quick, Draw!, I also tested them on 640 independently collected TU-Berlin sketches [2], 80 per shared category. I left out car and flower because TU-Berlin uses narrower labels for them, but the models still predicted over all ten classes. I reconstructed the drawing sequence from the SVG strokes and prepared each sketch at the same four completion levels.

| Split | Per class | Total |
| --- | ---: | ---: |
| Training | 2,000 | 20,000 |
| Validation | 300 | 3,000 |
| Held-out test | 500 | 5,000 |
| TU-Berlin external test | 80 | 640 |

Each validation and test sketch contributes four views, all within the same split.

## Baseline Model and Architecture

The baseline sees only the 64 × 64 image, inverted and scaled to [0, 1], so it gives a reference for what the model can guess from the shape on the canvas. Each block uses a zero-padded 3 × 3 convolution with stride 1, ReLU, and 2 × 2 max pooling with stride 2, with the number of output channels growing from 16 to 32 to 64 across the three blocks. Global average pooling reduces the last feature maps to 64 values, which pass through a fully connected ReLU layer with 128 units to produce ten category scores. In total, the CNN has 32,906 trainable parameters.

The second model keeps the same image encoder and adds a single unidirectional GRU with three inputs per point and 64 hidden units. The GRU summarizes the sequence up to the last visible point, and the model joins this summary with the 64 features from the image before passing them to the classifier. This brings the total to 54,346 trainable parameters.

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

To check whether the trained model used stroke order, I shuffled the recorded steps after the first point while keeping the image and the number of steps the same. On Quick, Draw!, top-1 accuracy fell from 52.36% to 45.38% at 25% completion and from 82.26% to 68.84% on full sketches. The model was sensitive to the order, although it had never been trained on shuffled sequences.

## Qualitative Results

To compare individual guesses, I took the first test sketch, ordered by category and index, where CNN–GRU went from a wrong guess at 25% to the right one at 50% and the CNN missed at that stage. From a different category, I took the first sketch where the CNN was right at 50% and CNN–GRU missed at all three stages shown. The examples below show where the extra input helped and where it did not.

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

When the airplane's upper outline appears at 50%, CNN–GRU moves *airplane* to first place, while the CNN switches to *car*. The bicycle goes the other way: the CNN gets it right once the two wheels appear, but CNN–GRU guesses *car* at that stage and *dog* when the drawing is complete, even though *bicycle* stays second throughout. CNN–GRU made more correct first guesses overall, but the CNN still did better on some drawings, and top-3 accuracy captures cases like the bicycle, where the combined model still had the right answer among its guesses.

## Discussion

At 25% on Quick, Draw!, CNN–GRU puts the right label in its top three 80.42% of the time, though its first guess is right only about half the time. A short list may be more useful than a single guess. The top guess is right for 80.6% of apples and 16.4% of cats; the model calls 152 of the 500 early cat sketches *apple*, when a rounded outline may be all it has.

Point spacing may explain part of the drop on TU-Berlin: its sketches had a median of 268.5 points after resampling, compared with 55 in the Quick, Draw! training set, so the GRU may see a similar stroke as many more, smaller steps. To check this, I kept the same visible sketches, images, and model weights, but gave the GRU a sparser sequence by keeping every fifth point within each stroke while keeping the start and end of each stroke. At 25% completion, top-1 accuracy rose from 47.34% to 57.19% (9.84 points; paired 95% CI: 6.40–13.59). The CNN also fell from 71.0% on Quick, Draw! to 43.3% on TU-Berlin for complete sketches in the same eight classes, so point spacing in the GRU input cannot explain the whole drop.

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
