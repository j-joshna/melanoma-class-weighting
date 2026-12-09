"""Compare the unweighted and class-weighted checkpoints on the held-out test split.

    python src/evaluate_melanoma.py

Writes results/metrics.csv, results/test_predictions_{none,balanced}.csv,
figures/confusion_matrix_{none,balanced}.png and figures/mel_false_negatives.png.
All decisions use argmax so the two models differ only in how they were trained.
"""
import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from prepare_ham10000 import CLASSES, SEED, lesion_dataset
from train_lesion_cnn import MODEL_DIR, REPO_ROOT, RESULTS_DIR, read_split

FIGURE_DIR = REPO_ROOT / "figures"
WEIGHTINGS = ("none", "balanced")
MEL = CLASSES.index("mel")
LABELS = list(range(len(CLASSES)))
GRID_COLUMNS = 8
SMALL_GROUP = 10


def predict_test(weighting: str, test_df: pd.DataFrame) -> np.ndarray:
    path = MODEL_DIR / f"{weighting}.keras"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run src/train_lesion_cnn.py --weighting {weighting}")
    model = keras.models.load_model(path)
    probs = model.predict(lesion_dataset(test_df, training=False), verbose=0)
    assert len(probs) == len(test_df), "prediction count does not match test rows"
    return probs


def score(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    y_pred = probs.argmax(axis=1)
    precision, recall, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    is_mel = y_true == MEL
    row = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        # Threshold-free: measures how well P(mel) ranks melanomas, independent of where argmax cuts.
        # PR-AUC's chance level is mel prevalence (~11%), not 0.5, so prevalence is reported with it.
        "mel_pr_auc": average_precision_score(is_mel, probs[:, MEL]),
        "mel_roc_auc": roc_auc_score(is_mel, probs[:, MEL]),
        "mel_prevalence": is_mel.mean(),
    }
    for i, name in enumerate(CLASSES):
        row[f"precision_{name}"] = precision[i]
        row[f"recall_{name}"] = recall[i]
    return row


def predictions_frame(test_df: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    preds = test_df[["image_id", "lesion_id", "dx", "dx_type", "localization", "age", "sex", "path"]].copy()
    preds["pred"] = [CLASSES[i] for i in probs.argmax(axis=1)]
    preds["p_mel"] = probs[:, MEL]
    preds["top_p"] = probs.max(axis=1)
    for i, name in enumerate(CLASSES):
        preds[f"p_{name}"] = probs[:, i]
    return preds


def plot_confusion(preds: pd.DataFrame, weighting: str) -> None:
    counts = confusion_matrix(preds["dx"], preds["pred"], labels=CLASSES)
    support = counts.sum(axis=1, keepdims=True)
    rates = np.divide(counts, support, out=np.zeros(counts.shape), where=support > 0)

    fig, ax = plt.subplots(figsize=(7.8, 6.5), layout="constrained")
    # Fixed 0-1 scale so the two models' figures can be compared cell by cell.
    image = ax.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for i, j in np.ndindex(rates.shape):
        ax.text(j, i, f"{rates[i, j]:.2f}\n({counts[i, j]})", ha="center", va="center",
                fontsize=8, color="white" if rates[i, j] > 0.55 else "black")
    ax.set_xticks(LABELS, CLASSES)
    ax.set_yticks(LABELS, [f"{name} (n={n})" for name, n in zip(CLASSES, support.ravel())])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"weighting={weighting}: test confusion, row-normalised\n"
                 "diagonal = per-class recall, raw counts in brackets")
    fig.colorbar(image, ax=ax, fraction=0.046, label="fraction of true class")
    fig.savefig(FIGURE_DIR / f"confusion_matrix_{weighting}.png", dpi=150)
    plt.close(fig)


def mel_false_negatives(preds: pd.DataFrame) -> pd.DataFrame:
    missed = preds[(preds["dx"] == "mel") & (preds["pred"] != "mel")]
    return missed.sort_values("p_mel")


def print_miss_breakdown(preds: pd.DataFrame, weighting: str) -> None:
    mel = preds[preds["dx"] == "mel"].assign(missed=lambda d: d["pred"] != "mel")
    for column in ("localization", "dx_type"):
        table = (mel.groupby(column)["missed"]
                 .agg(n_mel="size", missed="sum", miss_rate="mean")
                 .sort_values("n_mel", ascending=False))
        # One or two misses swing the rate by 10-50 points in tiny groups, so mark them as unreliable.
        table["note"] = np.where(table["n_mel"] < SMALL_GROUP, f"n<{SMALL_GROUP}, unreliable", "")
        print(f"\nweighting={weighting}: missed melanomas by {column} (counts are images)")
        print(table.to_string(float_format="{:.2f}".format))


def plot_mel_false_negatives(preds_by_model: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(len(preds_by_model), GRID_COLUMNS, squeeze=False, layout="constrained",
                             figsize=(2.4 * GRID_COLUMNS, 3.9 * len(preds_by_model)))
    for row_axes, (weighting, preds) in zip(axes, preds_by_model.items()):
        missed = mel_false_negatives(preds)
        # Images of one lesion get near-identical P(mel); one tile per lesion keeps the grid from
        # showing the same miss several times. keep="first" retains the lowest-P(mel) view.
        missed_lesions = missed.drop_duplicates("lesion_id", keep="first")
        mel = preds[preds["dx"] == "mel"]
        n_mel_images, n_mel_lesions = len(mel), mel["lesion_id"].nunique()
        print(f"weighting={weighting}: missed {len(missed)}/{n_mel_images} mel images, "
              f"{len(missed_lesions)}/{n_mel_lesions} mel lesions with at least one missed image")

        for ax in row_axes:
            ax.axis("off")
        row_axes[0].annotate(
            f"weighting={weighting}\n"
            f"{len(missed)}/{n_mel_images} images, {len(missed_lesions)}/{n_mel_lesions} lesions missed",
            xy=(-0.12, 0.5), xycoords="axes fraction", rotation=90,
            ha="right", va="center", fontsize=10, fontweight="bold",
        )
        if missed.empty:
            row_axes[0].text(0.5, 0.5, "no missed melanomas", ha="center", va="center")
        for ax, case in zip(row_axes, missed_lesions.head(GRID_COLUMNS).itertuples()):
            ax.imshow(plt.imread(case.path))
            ax.set_title(
                f"{case.image_id}\n{case.lesion_id}\n"
                f"true mel -> {case.pred} ({case.top_p:.2f})\n"
                f"P(mel) = {case.p_mel:.3f}\n"
                f"{case.dx_type} | {case.localization}",
                fontsize=7,
            )
    fig.suptitle("Test melanomas predicted non-mel under argmax: one image per lesion, "
                 "most confident misses first", fontsize=12)
    fig.savefig(FIGURE_DIR / "mel_false_negatives.png", dpi=150)
    plt.close(fig)


def main() -> None:
    keras.utils.set_random_seed(SEED)
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURE_DIR.mkdir(exist_ok=True)

    test_df = read_split("test")
    y_true = test_df["label"].to_numpy()

    metrics, preds_by_model = {}, {}
    for weighting in WEIGHTINGS:
        probs = predict_test(weighting, test_df)
        preds = predictions_frame(test_df, probs)
        metrics[weighting] = score(y_true, probs)
        preds.drop(columns="path").to_csv(RESULTS_DIR / f"test_predictions_{weighting}.csv", index=False)
        plot_confusion(preds, weighting)
        print_miss_breakdown(preds, weighting)
        preds_by_model[weighting] = preds

    plot_mel_false_negatives(preds_by_model)

    table = pd.DataFrame(metrics)
    table.index.name = "metric"
    table.round(4).to_csv(RESULTS_DIR / "metrics.csv")
    print(f"\ntest split: {len(test_df)} images, {test_df['lesion_id'].nunique()} lesions")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
