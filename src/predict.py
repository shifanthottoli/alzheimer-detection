"""
Inference script — predict Alzheimer's stage from a single MRI image
Usage: python src/predict.py --image path/to/mri.jpg
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os

MODEL_PATH = "models/alzheimer_cnn.keras"
IMG_SIZE   = (176, 176)
CLASS_NAMES = [
    "NonDemented",
    "VeryMildDemented",
    "MildDemented",
    "ModerateDemented"
]


def predict(img_path: str, model_path: str = MODEL_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train the model first."
        )

    model = load_model(model_path)

    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    probs = model.predict(img_array, verbose=0)[0]
    pred_idx = np.argmax(probs)
    pred_class = CLASS_NAMES[pred_idx]
    confidence = probs[pred_idx] * 100

    print(f"\n── Prediction ──────────────────")
    print(f"Image      : {img_path}")
    print(f"Prediction : {pred_class}")
    print(f"Confidence : {confidence:.2f}%")
    print(f"\nClass probabilities:")
    for cls, prob in zip(CLASS_NAMES, probs):
        bar = "█" * int(prob * 30)
        print(f"  {cls:<22} {prob*100:5.1f}%  {bar}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(image.load_img(img_path, target_size=IMG_SIZE))
    axes[0].set_title(f"Predicted: {pred_class}\nConfidence: {confidence:.1f}%")
    axes[0].axis("off")

    colors = ["#2ecc71" if i == pred_idx else "#95a5a6"
              for i in range(len(CLASS_NAMES))]
    axes[1].barh(CLASS_NAMES, probs * 100, color=colors)
    axes[1].set_xlabel("Probability (%)")
    axes[1].set_title("Class Probabilities")
    axes[1].set_xlim(0, 100)
    for i, v in enumerate(probs * 100):
        axes[1].text(v + 1, i, f"{v:.1f}%", va="center", fontsize=9)

    plt.suptitle("Alzheimer's Stage Prediction", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("results/prediction_output.png", dpi=150)
    plt.show()
    print("\nPlot saved → results/prediction_output.png")

    return pred_class, confidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict Alzheimer's stage from MRI image"
    )
    parser.add_argument("--image", required=True,
                        help="Path to MRI image file")
    parser.add_argument("--model", default=MODEL_PATH,
                        help="Path to trained model file")
    args = parser.parse_args()

    predict(args.image, args.model)
