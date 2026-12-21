# Defence outline — Traffic sign classification (GTSRB), level A

About 7 minutes. Figures are the `.png` files in the repository root; all numbers are in `PROJECT.md`.

## 1. Task (30 s)
- 43 types of German traffic signs, Kaggle GTSRB. Input: a 32×32 photo of a sign. Output: the class.
- Use case: driver assistance. The worst mistake is between two speed limits.

## 2. Data and the leakage trap (1 min) — `class_distribution.png`
- 39,209 images, but only ~1,300 physical signs: each sign is ~30 almost identical frames (a track).
- Class imbalance 10.7×.
- Random split → macro-F1 0.97 (the model has already seen the same sign). Split by track → 0.84. The honest
  number is the second one.
- So: `StratifiedGroupKFold` by track. 20% of the tracks form the test set, the rest is split into 5 folds.

## 3. Metric and baseline (30 s)
- Macro-F1: F1 for each class, then the average, so rare classes count equally.
- Baseline "always the most frequent class": 0.0025.

## 4. Models and one modelling choice (1 min) — `cv_fold_scores.png`
- Same 5 folds for all: KNN 0.37, decision tree 0.44, logistic regression 0.69, CNN 0.85.
- KNN Euclidean vs Manhattan: almost the same (+0.001). Pixel distance is the problem, not the distance formula.
- The CNN wins because convolution finds shapes anywhere in the picture.

## 5. CNN on the board (1 min) — cell 7
- 32×32×3 → conv 3×3, 16 filters, padding 1 → 32×32×16 (448 parameters = 3·3·3·16 + 16) → maxpool → 16×16×16.
- → conv 32 → 16×16×32 → pool → 8×8×32 → conv 64 → 8×8×64 → pool → 4×4×64 → flatten 1024.
- → dense 128 (131,200 parameters) → dense 43 → softmax. Total 160,331 parameters. Cross-entropy loss, Adam.

## 6. Paper: Cireşan et al. 2012 (1 min)
- Question: can CNNs reach human level on traffic signs?
- Method: several CNNs, each on a differently contrast-processed copy of the images; average their softmax.
- Result: 99.46%, better than humans.
- Limitation: no comparison with a same-size ensemble without pre-processing.
- My version: 3 CNNs (original / histeq / autocontrast) plus a control of 3 CNNs with different seeds.

## 7. Results of the paper idea (1 min) — `paper_comparison.png`
- 100% data: 1 CNN 0.85 → seed ensemble 0.88 → contrast ensemble 0.93. Better in 5/5 folds.
- 20% data: 0.36 → 0.40 → 0.55. The effect is much bigger with little data.
- Difference from the paper: with 20% data, a single histeq CNN was slightly better than the ensemble.

## 8. Final result and limitation (1 min) — `group_errors.png`, `failure_examples.png`
- Selected by validation: the contrast ensemble. Test macro-F1 0.951, accuracy 0.971 (single CNN 0.915).
- Errors by group: the ensemble most reduces errors on dark images (4.3% → 1.6%).
- Failure case: a blurry 20 km/h sign read as 30. Errors come in whole tracks.
- Limitation: the test set is from the same roads and cameras, and 32×32 pixels make digits hard to read.

## Possible questions
- **Why split by track?** Frames of one sign are almost identical, so they must not be in both train and
  validation (0.97 vs 0.84).
- **Why macro-F1 and not accuracy?** The classes are unbalanced 10.7×.
- **What is an ensemble?** Several models; their predicted probabilities are averaged.
- **How many parameters does conv1 have?** 3·3·3·16 + 16 = 448.
- **Output size of a convolution?** (W − K + 2P)/S + 1 = (32 − 3 + 2)/1 + 1 = 32.
- **Where could leakage hide?** Normalisation statistics come from the training part only, and the contrast is
  computed per image.
