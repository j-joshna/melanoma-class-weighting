# Does class weighting help a CNN catch melanoma?

HAM10000 has 10,015 dermoscopic images across seven skin lesion classes, and roughly two-thirds of them are benign nevi (`nv`). Under standard `argmax` classification, a model can hit ~77% accuracy simply by leaning heavily on `nv` while missing half the melanomas (`mel`).

I ran a controlled comparison of two MobileNetV2 models trained identically except for inverse-frequency class weights in the loss (`none` vs. `balanced`), evaluated on a held-out test set grouped by lesion so multiple views of the same lesion never cross splits.

## Setup

- **Splits (`src/prepare_ham10000.py`):** 5-fold `StratifiedGroupKFold` grouped on `lesion_id` (`7,470` unique lesions), divided into train (`6,048` images / `4,481` lesions), val (`1,992` / `1,494`), and test (`1,975` / `1,495`). In the test split, `nv` is 69.4% (`1,370`) and `mel` is 9.7% (`191` images across `115` lesions).
- **Training (`src/train_lesion_cnn.py`):** ImageNet-initialized MobileNetV2 (`224x224`, seed `2026`). Stage 1 trains only the 7-class head for up to 12 epochs (`lr=1e-3`); Stage 2 unfreezes the top 30 backbone layers for up to 20 epochs (`lr=1e-5`). `BatchNormalization` layers remain frozen in both stages. Checkpoints are selected by validation macro-F1 (`zero_division=0`).
- **Evaluation (`src/evaluate_melanoma.py`):** All classification decisions on the test set use `argmax` without post-hoc threshold tuning.

## Test results

Test split: 1,975 images (1,495 lesions). `mel` prevalence is 0.0967, which is also the random baseline for `mel_pr_auc`.

| Metric | `none` | `balanced` |
| --- | ---: | ---: |
| accuracy | 0.7727 | 0.7322 |
| macro_f1 | 0.5100 | 0.5472 |
| mel_pr_auc | 0.4163 | 0.3884 |
| mel_roc_auc | 0.8452 | 0.8261 |
| precision_akiec | 0.3871 | 0.3855 |
| recall_akiec | 0.3871 | 0.5161 |
| precision_bcc | 0.6207 | 0.5586 |
| recall_bcc | 0.5455 | 0.6263 |
| precision_bkl | 0.5855 | 0.5181 |
| recall_bkl | 0.4045 | 0.5864 |
| precision_df | 0.1000 | 0.2143 |
| recall_df | 0.0909 | 0.2727 |
| precision_mel | 0.4286 | 0.3255 |
| recall_mel | 0.4712 | 0.5079 |
| precision_nv | 0.8716 | 0.9255 |
| recall_nv | 0.9168 | 0.8066 |
| precision_vasc | 0.9231 | 0.6923 |
| recall_vasc | 0.5455 | 0.8182 |

Class weighting improves macro-F1 (`0.5100` to `0.5472`) and raises recall across every minority class—most visibly `vasc` (`0.5455` to `0.8182`), `bkl` (`0.4045` to `0.5864`), `akiec` (`0.3871` to `0.5161`), and `df` (`0.0909` to `0.2727`)—at the expense of overall accuracy (`0.7727` to `0.7322`), as `nv` recall drops from `0.9168` to `0.8066`.

For melanoma specifically, the gain under `argmax` is modest: `mel` recall moves from `0.4712` (`90/191` images) to `0.5079` (`97/191` images), cutting missed melanoma lesions from `70/115` to `67/115` (counting a lesion as missed if any of its views is predicted non-`mel`). Meanwhile, `mel` precision drops from `0.4286` to `0.3255` because more `nv` (`153` vs. `70`) and `bkl` (`34` vs. `37`) images get pulled into the `mel` column. Threshold-free `mel_roc_auc` (`0.8452` vs. `0.8261`) and `mel_pr_auc` (`0.4163` vs. `0.3884`) are slightly higher for the unweighted model, suggesting class weights mainly shift the `argmax` boundary rather than improving how well $P(\text{mel})$ ranks cases.

## Error analysis

| Unweighted (`none`) | Class-weighted (`balanced`) |
| :---: | :---: |
| ![Unweighted confusion matrix](figures/confusion_matrix_none.png) | ![Class-weighted confusion matrix](figures/confusion_matrix_balanced.png) |

Most missed melanomas are classified as `nv` (`67` under `none`, `41` under `balanced`) or `bkl` (`19` under `none`, `35` under `balanced`).

![Lowest P(mel) false negatives](figures/mel_false_negatives.png)

The grid above shows the 8 lowest-$P(\text{mel})$ false-negative melanomas per model, deduplicated to one view per `lesion_id` so multi-image lesions do not crowd the panel. All `191` test melanomas are histopathologically verified (`dx_type == histo`). Across anatomical sites with at least 10 test melanomas, `balanced` lowers miss rates on `back` (`0.46` to `0.38`, `n=48`), `lower extremity` (`0.53` to `0.47`, `n=40`), and `upper extremity` (`0.39` to `0.36`, `n=33`), leaves `trunk` unchanged (`0.62`, `n=13`), and misses more on `face` (`0.59` to `0.68`, `n=22`). Sites with fewer than 10 test melanomas (`chest`, `abdomen`, `neck`, `foot`, `ear`, `scalp`) are too small to interpret reliably.

## Caveats

- **Image-level vs. lesion-level counts:** `metrics.csv` and the confusion matrices score individual images, so lesions with 2–4 photographs contribute multiple times to those counts.
- **Small test subgroups:** Rare classes (`df` has `11` test images across `8` lesions) and small anatomical sites (`n < 10`) have wide variance.
- **No probability calibration or threshold tuning:** Both models are compared at `argmax` to isolate the training loss change; clinical screening setups would tune operating thresholds on validation data instead.
- **Run-to-run GPU variance:** Seed `2026` fixes data splits, initialization, and augmentation draws, but CUDA non-determinism can still cause small metric shifts across runs.

## Run

```bash
pip install -r requirements.txt
python src/prepare_ham10000.py
python src/train_lesion_cnn.py --weighting none
python src/train_lesion_cnn.py --weighting balanced
python src/evaluate_melanoma.py
