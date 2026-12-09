"""Download HAM10000, attach image paths, and write lesion-grouped train/val/test splits.

    python src/prepare_ham10000.py

Writes splits/{train,val,test}.csv. The training and evaluation scripts import
lesion_dataset() from here so every stage decodes images the same way.
"""
import itertools
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold

SEED = 2026
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
IMAGE_SIZE = 224
KAGGLE_HANDLE = "kmader/skin-cancer-mnist-ham10000"
SPLIT_DIR = Path(__file__).resolve().parents[1] / "splits"


def load_metadata(dataset_dir: Path) -> pd.DataFrame:
    matches = sorted(dataset_dir.rglob("HAM10000_metadata.csv"))
    if not matches:
        raise FileNotFoundError(f"HAM10000_metadata.csv not found under {dataset_dir}")
    meta_csv = matches[0]
    meta = pd.read_csv(meta_csv)

    image_paths = {p.stem: str(p) for p in meta_csv.parent.glob("HAM10000_images_part_*/*.jpg")}
    meta["path"] = meta["image_id"].map(image_paths)
    missing = meta.loc[meta["path"].isna(), "image_id"]
    if not missing.empty:
        raise FileNotFoundError(
            f"{len(missing)} metadata rows have no JPEG under {meta_csv.parent}, "
            f"e.g. {missing.head(3).tolist()}"
        )

    unknown = set(meta["dx"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"unexpected dx labels in metadata: {sorted(unknown)}")
    meta["label"] = meta["dx"].map(CLASSES.index)
    return meta


def split_by_lesion(meta: pd.DataFrame) -> dict[str, pd.DataFrame]:
    # Stratifying on dx while grouping on lesion_id only makes sense if each lesion has one diagnosis.
    dx_per_lesion = meta.groupby("lesion_id")["dx"].nunique()
    assert (dx_per_lesion == 1).all(), "some lesion_ids carry more than one dx label"

    # Images of one lesion are near-duplicates (re-shoots at different zoom/angle), so a lesion split
    # across sets lets the model score by recognising the lesion rather than the diagnosis.
    # Unstratified GroupShuffleSplit can leave only a handful of df/vasc lesions in test, making
    # their per-class recall noise; StratifiedGroupKFold keeps groups whole and class ratios close.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    dev_idx, test_idx = next(outer.split(meta, meta["dx"], groups=meta["lesion_id"]))
    dev = meta.iloc[dev_idx]

    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(inner.split(dev, dev["dx"], groups=dev["lesion_id"]))

    return {
        "train": dev.iloc[train_idx].reset_index(drop=True),
        "val": dev.iloc[val_idx].reset_index(drop=True),
        "test": meta.iloc[test_idx].reset_index(drop=True),
    }


def assert_no_leakage(splits: dict[str, pd.DataFrame], n_total: int) -> None:
    for a, b in itertools.combinations(splits, 2):
        shared = set(splits[a]["lesion_id"]) & set(splits[b]["lesion_id"])
        assert not shared, f"{len(shared)} lesion_ids in both {a} and {b}, e.g. {sorted(shared)[:3]}"
        shared_images = set(splits[a]["image_id"]) & set(splits[b]["image_id"])
        assert not shared_images, f"{len(shared_images)} image_ids in both {a} and {b}"
    assert sum(len(df) for df in splits.values()) == n_total, "splits do not cover every image exactly once"


def describe_splits(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    per_split = []
    for name, df in splits.items():
        counts = df.groupby("dx").agg(images=("image_id", "size"), lesions=("lesion_id", "nunique"))
        counts.columns = pd.MultiIndex.from_product([[name], counts.columns])
        per_split.append(counts)
    table = pd.concat(per_split, axis=1).reindex(CLASSES).fillna(0).astype(int)
    table.loc["total"] = table.sum()
    return table


def _load_resized(path, label):
    image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    image = tf.image.resize(image, (IMAGE_SIZE, IMAGE_SIZE), antialias=True)
    return tf.cast(tf.round(image), tf.uint8), label


def _augment(image, label):
    # Dermoscopy has no canonical orientation, so flips and quarter turns preserve the label without
    # the edge interpolation of arbitrary-angle rotation. Colour jitter is left out: lesion colour
    # (blue-white veil, regression areas) is itself diagnostic.
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_flip_up_down(image)
    image = tf.image.rot90(image, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
    return image, label


def _to_model_input(image, label):
    return tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(image, tf.float32)), label


def lesion_dataset(split_df: pd.DataFrame, training: bool, batch_size: int = 32) -> tf.data.Dataset:
    paths = split_df["path"].to_numpy()
    labels = split_df["label"].to_numpy(dtype=np.int32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(_load_resized, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    # Cache uint8 pixels (~150 KB per image) so the train split fits in Colab RAM; augmentation runs
    # after the cache so each epoch still draws fresh flips and rotations.
    ds = ds.cache()

    if training:
        ds = ds.shuffle(len(split_df), seed=SEED, reshuffle_each_iteration=True)
        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    # Without shuffling and with deterministic maps, batch order equals split_df row order, so
    # evaluation can join predictions back to image_id, lesion_id, dx_type and localization.
    ds = ds.map(_to_model_input, num_parallel_calls=tf.data.AUTOTUNE, deterministic=not training)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def main() -> None:
    dataset_dir = Path(kagglehub.dataset_download(KAGGLE_HANDLE))
    meta = load_metadata(dataset_dir)
    splits = split_by_lesion(meta)
    assert_no_leakage(splits, n_total=len(meta))

    print(f"{len(meta)} images, {meta['lesion_id'].nunique()} lesions\n")
    print(describe_splits(splits).to_string(), "\n")
    for name, df in splits.items():
        print(f"{name:>5}: {len(df) / len(meta):.1%} of images, "
              f"always-predict-nv accuracy {(df['dx'] == 'nv').mean():.1%}")

    SPLIT_DIR.mkdir(exist_ok=True)
    for name, df in splits.items():
        df.to_csv(SPLIT_DIR / f"{name}.csv", index=False)
    print(f"\nwrote {', '.join(f'{n}.csv' for n in splits)} to {SPLIT_DIR}")


if __name__ == "__main__":
    main()
