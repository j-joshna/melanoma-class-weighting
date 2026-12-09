"""Fine-tune MobileNetV2 on the lesion-grouped HAM10000 splits.

    python src/train_lesion_cnn.py --weighting none
    python src/train_lesion_cnn.py --weighting balanced

Stage 1 trains a 7-way head on a frozen backbone; stage 2 unfreezes the top of the backbone.
The checkpoint with the best validation macro-F1 across both stages is saved to
models/{weighting}.keras, with per-epoch history in results/.
"""
import argparse
import json
from pathlib import Path

import keras
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

from prepare_ham10000 import CLASSES, IMAGE_SIZE, SEED, SPLIT_DIR, lesion_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO_ROOT / "models"
RESULTS_DIR = REPO_ROOT / "results"
FINETUNE_LAYERS = 30


class ValMacroF1(keras.callbacks.Callback):
    """Adds val_macro_f1 to the epoch logs and saves the best checkpoint across both stages.

    Must come before EarlyStopping in the callback list so the metric is in logs when it reads them.
    """

    def __init__(self, val_ds, val_labels: np.ndarray, checkpoint_path: Path):
        super().__init__()
        self.val_ds = val_ds
        self.val_labels = val_labels
        self.checkpoint_path = checkpoint_path
        self.best_f1 = -1.0
        self.best_epoch = None
        self.stage = None

    def on_epoch_end(self, epoch, logs=None):
        predicted = self.model.predict(self.val_ds, verbose=0).argmax(axis=1)
        # Fixed label list so a class the model never predicts scores 0 rather than dropping out
        # of the average, which would flatter a model that ignores df or vasc.
        f1 = f1_score(self.val_labels, predicted, labels=list(range(len(CLASSES))),
                      average="macro", zero_division=0)
        logs["val_macro_f1"] = f1
        if f1 > self.best_f1:
            self.best_f1, self.best_epoch = f1, (self.stage, epoch + 1)
            self.model.save(self.checkpoint_path)
        print(f" - val_macro_f1: {f1:.4f} (best {self.best_f1:.4f})")


def build_model() -> tuple[keras.Model, keras.Model]:
    backbone = keras.applications.MobileNetV2(
        include_top=False, weights="imagenet", input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
    )
    backbone.trainable = False
    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    # training=False pins BatchNormalization to its ImageNet moving statistics even after
    # unfreezing; with ~6k images and batch 32, re-estimated batch stats would be noisy.
    features = backbone(inputs, training=False)
    features = keras.layers.GlobalAveragePooling2D()(features)
    features = keras.layers.Dropout(0.3)(features)
    outputs = keras.layers.Dense(len(CLASSES), activation="softmax")(features)
    return keras.Model(inputs, outputs), backbone


def unfreeze_top(backbone: keras.Model, n_layers: int) -> None:
    backbone.trainable = True
    for layer in backbone.layers[:-n_layers]:
        layer.trainable = False
    # Inference mode alone still lets gamma/beta update; freezing them keeps BN fully pretrained.
    for layer in backbone.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False


def balanced_class_weights(train_labels: np.ndarray) -> dict[int, float]:
    classes = np.arange(len(CLASSES))
    weights = compute_class_weight("balanced", classes=classes, y=train_labels)
    return dict(zip(classes.tolist(), weights.tolist()))


def read_split(name: str) -> pd.DataFrame:
    path = SPLIT_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run src/prepare_ham10000.py first")
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weighting", choices=["none", "balanced"], required=True)
    parser.add_argument("--head-epochs", type=int, default=12)
    parser.add_argument("--finetune-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    # Fixes weight init, shuffling and augmentation draws. cuDNN kernels are still not bit-exact
    # run to run, so expect small metric drift on GPU rather than identical numbers.
    keras.utils.set_random_seed(SEED)
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    train_df, val_df = read_split("train"), read_split("val")
    train_ds = lesion_dataset(train_df, training=True, batch_size=args.batch_size)
    val_ds = lesion_dataset(val_df, training=False, batch_size=args.batch_size)

    # Weights come from the training split only so val/test class frequencies never shape training.
    class_weight = balanced_class_weights(train_df["label"].to_numpy()) if args.weighting == "balanced" else None
    if class_weight:
        print("class weights:", {CLASSES[k]: round(v, 2) for k, v in class_weight.items()})

    model, backbone = build_model()
    checkpoint_path = MODEL_DIR / f"{args.weighting}.keras"
    f1_tracker = ValMacroF1(val_ds, val_df["label"].to_numpy(), checkpoint_path)

    def early_stop():
        return keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max",
                                             patience=args.patience, restore_best_weights=True)

    f1_tracker.stage = "head"
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    head = model.fit(train_ds, validation_data=val_ds, epochs=args.head_epochs,
                     class_weight=class_weight, callbacks=[f1_tracker, early_stop()])
    head_epochs_run = len(head.history["loss"])

    # Stage 2 starts from the best head weights (restored by EarlyStopping), with a learning rate
    # low enough that the pretrained filters are adjusted rather than overwritten.
    f1_tracker.stage = "finetune"
    unfreeze_top(backbone, FINETUNE_LAYERS)
    model.compile(optimizer=keras.optimizers.Adam(1e-5),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    finetune = model.fit(train_ds, validation_data=val_ds, initial_epoch=head_epochs_run,
                         epochs=head_epochs_run + args.finetune_epochs,
                         class_weight=class_weight, callbacks=[f1_tracker, early_stop()])

    history = pd.concat([
        pd.DataFrame(head.history).assign(stage="head"),
        pd.DataFrame(finetune.history).assign(stage="finetune"),
    ], ignore_index=True)
    history.insert(0, "epoch", np.arange(1, len(history) + 1))
    history.to_csv(RESULTS_DIR / f"history_{args.weighting}.csv", index=False)

    best_stage, best_epoch = f1_tracker.best_epoch
    summary = {
        "weighting": args.weighting,
        "seed": SEED,
        "best_val_macro_f1": round(f1_tracker.best_f1, 4),
        "best_stage": best_stage,
        "best_epoch": best_epoch,
        "finetuned_layers": FINETUNE_LAYERS,
        "class_weight": {CLASSES[k]: v for k, v in class_weight.items()} if class_weight else None,
        "args": vars(args),
    }
    (RESULTS_DIR / f"train_{args.weighting}.json").write_text(json.dumps(summary, indent=2))
    print(f"\nbest val macro-F1 {f1_tracker.best_f1:.4f} at {best_stage} epoch {best_epoch}; "
          f"saved {checkpoint_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
