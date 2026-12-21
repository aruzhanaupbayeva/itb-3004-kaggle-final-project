# Project report

## Submission details

- Project title: Traffic sign classification with a simple CNN and a CNN ensemble (GTSRB)
- Target level (A, B, or D): **A**
- Kaggle competition or dataset URL: https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
- Repository URL: https://github.com/YOUR_LOGIN/itb-3004-kaggle-final-project <!-- TODO: replace YOUR_LOGIN -->

Follow the submission steps in [README.md](README.md).

## Prediction task and data

**Question.** Given a photo of a German traffic sign, which of 43 sign types is it? This is multi-class image
classification.

**Intended use.** Sign recognition is a part of driver-assistance systems, for example showing the current speed
limit to the driver. A mistake between two speed limits (e.g. 20 vs 30 km/h) is the most costly kind of error.

**Target and unit of observation.** Target: `ClassId` (0-42). One row = one image. The images come in **tracks**:
about 30 frames of the *same physical sign*, taken while a car drives past it. The file name
`Train/<class>/<class>_<track>_<frame>.png` contains the track number.

**Data.** The Kaggle dataset "GTSRB - German Traffic Sign Recognition Benchmark". I use `Train.csv` and the
`Train/` images: 39,209 images, 43 classes. `Train.csv` gives the bounding box of the sign (ROI) and the class.

**Source terms.** GTSRB is a public research benchmark (Stallkamp et al., 2011); Kaggle is the download point. No
images are committed to this repository: the data folder is in `.gitignore`.

**How to get the data.** On Kaggle, open the notebook and click *Add Input* → search "gtsrb german traffic sign"
→ *Add*. Locally, download `archive.zip` from the URL above and unzip it into `data/`, so that `data/Train.csv`
exists.

## Data preparation and split

**Data issues** (notebook cell 4):

| Issue | What I found | What I did |
| --- | --- | --- |
| Near-duplicate images | 1,307 tracks of 29-30 frames of the same sign | Split by track, not by image (below) |
| Class imbalance | 210 images (class 0, 20 km/h) to 2,250 (class 2, 50 km/h), ratio 10.7 | Macro-F1 as the metric; stratified splits |
| Different image sizes | Width 25-243 px | Crop the sign by its ROI box, resize to 32×32 |
| Dark images | Median brightness 78/255; 10% of images below 28 | Contrast versions of the images (paper idea); dark vs not-dark error comparison |
| Missing values | None | Nothing to do |

**Split** (cell 6). I use `StratifiedGroupKFold` with groups = tracks, so all frames of one sign are always on the
same side.

1. **Test set:** 20% of the tracks (7,858 images, 262 tracks). It is not used for any decision; it is evaluated
   once at the end.
2. **Development set:** the other 31,346 images, split into **5 folds** (≈25,000 train / 6,270 validation each)
   for comparing models.
3. The code checks with `assert` that no track appears on both sides of any split.

**Why grouping by track matters** (cell 13). The same CNN on the same data:

| Split | Tracks on both sides | Validation macro-F1 |
| --- | --- | --- |
| Grouped by track (used) | 0 | 0.8368 |
| Random images | 1,044 | 0.9709 |

With a random split, the model has already seen almost the same picture of the same sign during training, so the
score is too optimistic. The grouped score is the honest one.

**Other leakage guards.**
- The pixel mean and standard deviation for the CNN are computed on the training part only.
- The contrast versions are made image by image, so no information comes from other images.
- The "dark" threshold comes from the development set, not the test set.

## Metric, baseline, and experiments

**Metric: macro-F1, higher is better.**
- F1 is computed for each of the 43 classes and then averaged, so rare signs count as much as frequent ones.
- With a 10.7× imbalance, accuracy would mostly reflect the frequent classes. Accuracy is still reported.

**Baseline:** always predict the most frequent class. Macro-F1 = 0.0025.

**Models** (cells 7-8; all on the same 5 folds):

- **Logistic regression** on the 1,024 grey pixels (32×32).
- **KNN** (k = 5) on the same pixels.
- **Decision tree** (Gini, max depth 20) on the same pixels.
- **CNN:**
  - layers: Conv(3→16) → ReLU → MaxPool → Conv(16→32) → ReLU → MaxPool → Conv(32→64) → ReLU → MaxPool → Flatten
    → Dense(128) → ReLU → Dense(43) → softmax;
  - 160,331 parameters (layer-by-layer table in cell 7);
  - training: cross-entropy loss, Adam (lr 0.001), 12 epochs, batch 128.

**Modelling choice compared, all else fixed:** the KNN distance, Euclidean vs Manhattan.

**Validation results, macro-F1 by fold** (cells 9-10):

| Model | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Std |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Majority class (baseline) | 0.0025 | 0.0025 | 0.0025 | 0.0025 | 0.0023 | 0.0025 | 0.0001 |
| KNN, Euclidean | 0.3715 | 0.3886 | 0.3706 | 0.3628 | 0.3687 | 0.3724 | 0.0096 |
| KNN, Manhattan | 0.3758 | 0.4008 | 0.3778 | 0.3724 | 0.3412 | 0.3736 | 0.0213 |
| Decision tree | 0.4018 | 0.4554 | 0.4760 | 0.4497 | 0.4292 | 0.4424 | 0.0281 |
| Logistic regression | 0.7006 | 0.6997 | 0.6998 | 0.6445 | 0.7073 | 0.6904 | 0.0258 |
| CNN | 0.8368 | 0.8457 | 0.8460 | 0.8707 | 0.8650 | 0.8528 | 0.0143 |
| Ensemble: 3 CNNs, same images, different seeds | 0.8768 | 0.8559 | 0.8498 | 0.9156 | 0.8903 | 0.8777 | 0.0267 |
| **Ensemble: 3 CNNs on raw / histeq / autocontrast images** | 0.9116 | 0.9286 | 0.9351 | 0.9413 | 0.9179 | **0.9269** | 0.0122 |

**How the results varied.**
- **KNN distance.** Manhattan vs Euclidean makes almost no difference: +0.0012 on average, better in 4 of 5 folds,
  and much smaller than the fold-to-fold spread. Distances between raw pixels are a poor similarity for photos
  taken from different positions and in different light, whichever distance is used.
- **Model families.** The CNN is far ahead of all pixel-based classic models. Convolutions find the same shape
  anywhere in the image, while KNN and the tree compare pixel by pixel.
- **Folds.** Scores move by 1-3 points between folds. Fold 3 is the easiest for most models, so part of the
  variation comes from which signs land in which fold.

**Choosing the final model.** Rule fixed in advance: the highest mean validation macro-F1. That is the contrast
ensemble (0.9269), which also beats the single CNN in 5/5 folds. It is retrained on the whole development set and
evaluated once on the test set.

## Final result and limitations

**Test results** (7,858 images from 262 tracks that were never used before; cell 12):

| Model | Test macro-F1 | Test accuracy |
| --- | --- | --- |
| Majority class (baseline) | 0.0025 | 0.0573 |
| KNN, Euclidean | 0.4307 | 0.4803 |
| Decision tree | 0.4973 | 0.5816 |
| Logistic regression | 0.7786 | 0.8213 |
| CNN | 0.9150 | 0.9488 |
| Ensemble, different seeds | 0.9281 | 0.9612 |
| **Selected: contrast ensemble** | **0.9511** | **0.9710** |

The test scores are higher than the validation means because the final models train on all 31,346 development
images instead of ≈25,000. Only the selected model matters for the final result; the others are shown for
comparison.

**Errors by group** (cell 14, `figures/group_errors.png`):

| Group (test set) | Images | Tracks | Error, single CNN | Error, selected ensemble |
| --- | --- | --- | --- | --- |
| Dark (brightness < 47.7) | 2,081 | 104 | 4.28% | 1.63% |
| Not dark | 5,777 | 219 | 5.42% | 3.36% |
| Speed-limit signs (classes 0-5, 7, 8) | 2,579 | 86 | 5.47% | 2.87% |
| Other signs | 5,279 | 176 | 4.94% | 2.92% |

(A track can have frames on both sides of the brightness threshold, so the track counts add up to more than 262.)

**What the comparison shows.**
- The ensemble cuts the error in every group. The biggest drop is on **dark** images (4.28% → 1.63%), which is
  what the contrast versions are meant to do.
- After that, dark images are no longer the problem: the remaining errors are mostly on normal-brightness images.

**Failure case** (`figures/failure_examples.png`, cell 14). Errors come in **whole tracks**.
- The most frequent confusions are class 32 → 41 (30 errors: "end of all limits" vs "end of no passing", both grey
  discs with a diagonal stripe), class 30 → 11 (23 errors: two red-bordered triangles), 80 → 60 km/h (17) and 20 → 30 km/h (10).
- The failure examples show one blurry, washed-out 20 km/h sign whose frames are almost all read as 30 km/h. At
  32×32 pixels the digit "2" is hard to tell from "3".
- Because the frames of a track look almost the same, one difficult physical sign becomes 20-30 errors.

**Limitations.**
- The test set comes from the same roads, cameras and season as the training data. It shows how well the model
  works on new signs, not in other countries or weather.
- The 32×32 resolution limits how well digits on speed signs can be read.
- One train/test split with seed 42 is used. The fold-to-fold std shows the expected variation.

No Kaggle leaderboard applies: this is a dataset, not a competition.

## Reproduction steps

1. **Environment.** A Kaggle Notebook (Python 3, CPU is enough; GPU is faster) already has all packages. Locally:
   `pip install -r requirements.txt` (numpy, pandas, matplotlib, pillow, torch, scikit-learn).
2. **Data.** Kaggle: *Add Input* → the GTSRB dataset. Locally: unzip the Kaggle `archive.zip` into `data/`.
3. **Run.** Open [`gtsrb_project.ipynb`](gtsrb_project.ipynb) and run all 15 cells in order (*Run All*). It takes
   about 1 hour on CPU. Tables are saved to `/kaggle/working` (or `results/` locally) and figures to `figures/`.
4. **Seeds.** `SEED = 42` fixes the test split, the folds, the 20% subsample and the CNN initialisation (the seed
   ensemble uses 43 and 44). Results can differ slightly between CPU and GPU.

## Sources and assistance

- **Data:** J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel, "The German Traffic Sign Recognition Benchmark: A
  multi-class classification competition", IJCNN 2011; Kaggle copy at the URL above.
- **Paper:** D. Cireşan, U. Meier, J. Schmidhuber, "Multi-column Deep Neural Networks for Image Classification",
  CVPR 2012, https://arxiv.org/abs/1202.2745; and D. Cireşan, U. Meier, J. Masci, J. Schmidhuber, "Multi-column
  deep neural network for traffic sign classification", *Neural Networks* 32 (2012) 333-338.
- **Libraries:** PyTorch (CNN), scikit-learn (classic models, splits, metrics), Pillow (images, histogram
  equalisation, autocontrast), numpy, pandas, matplotlib.
- **No Kaggle notebooks or other external code** were copied.
- **AI assistance:** the code and a first draft of this report were prepared with help from Claude (Anthropic). I
  chose the task and dataset, ran the notebook on Kaggle, checked the results and can explain every step.

## Defence materials

Defence outline: [`defence/outline.md`](defence/outline.md).

## Related machine learning paper (A level)

**Citation.** D. Cireşan, U. Meier, J. Schmidhuber. *Multi-column Deep Neural Networks for Image Classification.*
CVPR 2012. https://arxiv.org/abs/1202.2745. The traffic-sign results are in the journal version: *Neural Networks*
32 (2012) 333-338.

**Research question.** Can CNNs trained with ordinary back-propagation reach human accuracy on image tasks such as
traffic signs?

**Method.** Several CNNs ("columns") are trained, each on a *differently pre-processed* version of the same images
(for example contrast adjustment and histogram equalisation). The final prediction is the **average of their
softmax outputs**, i.e. an ensemble.

**Key result and limitation.** On GTSRB this ensemble reached a 99.46% recognition rate and was the only method
better than humans. *Limitation:* the paper does not compare against an ensemble of the same size *without*
different pre-processing. It is therefore unclear how much of the gain comes from the pre-processing and how much
simply from averaging several networks.

**What I implemented and my hypothesis** (cells 5, 8).
- An ensemble of 3 identical CNNs: one on the original images, one on **histogram-equalised** images, one on
  **autocontrast** images. The contrast is changed only on the brightness channel. The 3 softmax outputs are
  averaged.
- A **control** that the paper does not have: 3 CNNs on the same original images, different only by random seed.
- *Hypothesis:* the contrast ensemble beats one CNN *and* the seed ensemble, so the different pre-processing
  matters, not only the number of models.

**Comparison with and without the idea** (same folds, same CNN, same training; only the input images change;
`figures/paper_comparison.png`):

| Training data | 1 CNN | 3 CNNs, different seeds | 3 CNNs, different contrast | Contrast ensemble vs 1 CNN | Contrast ensemble vs seed ensemble |
| --- | --- | --- | --- | --- | --- |
| 100% | 0.8528 ± 0.0143 | 0.8777 ± 0.0267 | **0.9269 ± 0.0122** | +0.074 (5/5 folds) | +0.049 (5/5 folds) |
| 20% of the tracks (robustness check) | 0.3587 ± 0.0170 | 0.3993 ± 0.0128 | **0.5492 ± 0.0286** | +0.191 (5/5 folds) | +0.150 (5/5 folds) |

Values are validation macro-F1, mean ± std over the 5 folds. On the test set: 0.9150 → 0.9281 → 0.9511.

**Changed condition: less training data.** In every fold, only 20% of the tracks of each class are kept for
training (≈5,000 images instead of ≈25,000); validation stays the same. This is realistic: a new sign type or a new
country starts with few examples.

**What my results say about the paper.**
- **Agreement.** Different contrast versions + averaging beat a single CNN in every fold, with full and with
  reduced data. They also beat the same-size ensemble without pre-processing, so the gain is not only "more
  models": the pre-processing itself helps.
- **Stronger with less data.** The gain grows from +0.07 to +0.19 macro-F1 when only 20% of the data is used.
- **Difference.** With 20% of the data, the single histeq CNN (0.5626) is slightly better than the whole ensemble
  (0.5492): the weak CNN on original images pulls the average down. A simple average is not always the best way to
  combine.
- **Caveat.** All runs use the same 12 epochs, so with 20% of the data the CNN makes 5× fewer training steps.
  Contrast-normalised images probably make training faster, so part of the large gap may be faster learning, not
  only better generalisation.
- **Scale.** My CNNs are much smaller than the paper's (160k parameters, 12 epochs), so my absolute scores are
  lower than 99.46%. The relative effect is what I compare.
