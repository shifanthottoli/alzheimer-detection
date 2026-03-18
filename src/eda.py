"""
EDA script — explore the dataset before training
Run: python src/eda.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from collections import Counter

DATA_DIR    = "data/alzheimer_dataset"
RESULTS_DIR = "results"
IMG_SIZE    = (176, 176)

CLASS_NAMES = [
    "NonDemented",
    "VeryMildDemented",
    "MildDemented",
    "ModerateDemented"
]

os.makedirs(RESULTS_DIR, exist_ok=True)


def count_samples(split="train"):
    counts = {}
    split_dir = os.path.join(DATA_DIR, split)
    for cls in CLASS_NAMES:
        cls_path = os.path.join(split_dir, cls)
        if os.path.exists(cls_path):
            counts[cls] = len(os.listdir(cls_path))
        else:
            counts[cls] = 0
    return counts


def plot_class_distribution():
    train_counts = count_samples("train")
    test_counts  = count_samples("test")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12"]

    for ax, (counts, title) in zip(axes, [
        (train_counts, "Train Set"),
        (test_counts,  "Test Set")
    ]):
        bars = ax.bar(range(len(CLASS_NAMES)),
                      list(counts.values()), color=colors)
        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, rotation=15, ha="right")
        ax.set_title(f"Class Distribution — {title}", fontweight="bold")
        ax.set_ylabel("Number of Images")
        for bar, val in zip(bars, counts.values()):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 20, str(val),
                    ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "class_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Class distribution saved → {path}")


def plot_sample_images():
    fig = plt.figure(figsize=(16, 10))
    gs  = gridspec.GridSpec(4, 5, figure=fig)

    for row, cls in enumerate(CLASS_NAMES):
        cls_path = os.path.join(DATA_DIR, "train", cls)
        if not os.path.exists(cls_path):
            continue
        files = [f for f in os.listdir(cls_path)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))][:5]

        for col, fname in enumerate(files):
            ax = fig.add_subplot(gs[row, col])
            img = load_img(os.path.join(cls_path, fname),
                           target_size=IMG_SIZE, color_mode="grayscale")
            ax.imshow(np.array(img), cmap="gray")
            ax.axis("off")
            if col == 0:
                ax.set_ylabel(cls, fontsize=9, fontweight="bold",
                              rotation=90, labelpad=5)

    plt.suptitle("Sample MRI Images per Class", fontsize=14,
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "sample_images.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Sample images saved → {path}")


def pixel_intensity_analysis():
    means, stds = [], []
    for cls in CLASS_NAMES:
        cls_path = os.path.join(DATA_DIR, "train", cls)
        if not os.path.exists(cls_path):
            continue
        files = [f for f in os.listdir(cls_path)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))][:100]
        for fname in files:
            img = img_to_array(
                load_img(os.path.join(cls_path, fname),
                         target_size=IMG_SIZE, color_mode="grayscale")
            ) / 255.0
            means.append(img.mean())
            stds.append(img.std())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(means, bins=50, color="#3498db", edgecolor="white")
    axes[0].set_title("Pixel Intensity Mean Distribution")
    axes[0].set_xlabel("Mean Pixel Value")
    axes[0].set_ylabel("Count")

    axes[1].hist(stds, bins=50, color="#e74c3c", edgecolor="white")
    axes[1].set_title("Pixel Intensity Std Distribution")
    axes[1].set_xlabel("Std of Pixel Values")
    axes[1].set_ylabel("Count")

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "pixel_intensity.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Pixel intensity analysis saved → {path}")


def main():
    print("── Dataset Summary ──────────────────────────────")
    for split in ["train", "test"]:
        counts = count_samples(split)
        total  = sum(counts.values())
        print(f"\n{split.upper()} SET  (total: {total})")
        for cls, n in counts.items():
            pct = (n / total * 100) if total > 0 else 0
            print(f"  {cls:<25} {n:>5}  ({pct:.1f}%)")

    print("\n── Generating plots ──────────────────────────────")
    plot_class_distribution()
    plot_sample_images()
    pixel_intensity_analysis()
    print("\n✓ EDA complete. All plots saved to results/")


if __name__ == "__main__":
    main()
