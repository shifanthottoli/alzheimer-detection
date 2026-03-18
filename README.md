# Alzheimer's Disease Detection and Staging

CNN-based multi-class classification of MRI brain scans into four Alzheimer's stages using TensorFlow/Keras.

---

## Problem Statement

Alzheimer's disease progresses through distinct stages, each visible in MRI scans. Early and accurate staging is critical for treatment planning. This project builds a deep learning model to automatically classify MRI images into four stages:

| Class | Description |
|---|---|
| **NonDemented** | No signs of Alzheimer's |
| **VeryMildDemented** | Very early stage, subtle changes |
| **MildDemented** | Noticeable cognitive decline |
| **ModerateDemented** | Significant cognitive impairment |

---

## Key Challenge: Class Imbalance

The dataset is heavily imbalanced — `ModerateDemented` has far fewer samples than `NonDemented`. Two strategies were used to address this:

1. **Data Augmentation** — rotation, flipping, zoom applied during training to synthetically increase minority class variation
2. **Class Weights** — computed via `sklearn.utils.class_weight.compute_class_weight` so the model is penalised more for misclassifying rare classes

---

## Model Architecture

Custom CNN with 4 convolutional blocks + GlobalAveragePooling:

```
Input (176×176×3)
  → Conv Block 1: Conv2D(32) × 2 + BatchNorm + MaxPool + Dropout(0.25)
  → Conv Block 2: Conv2D(64) × 2 + BatchNorm + MaxPool + Dropout(0.25)
  → Conv Block 3: Conv2D(128) × 2 + BatchNorm + MaxPool + Dropout(0.25)
  → Conv Block 4: Conv2D(256) + BatchNorm + GlobalAveragePooling
  → Dense(512) → Dropout(0.5)
  → Dense(128) → Dropout(0.3)
  → Dense(4, softmax)
```

**Optimizer:** Adam (lr=1e-4)  
**Loss:** Categorical Crossentropy  
**Callbacks:** EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

---

## Results

| Metric | Score |
|---|---|
| Test Accuracy | **93%** |
| Evaluation | Confusion Matrix (per-class) |

> Raw accuracy alone is misleading on imbalanced datasets. The confusion matrix confirmed balanced performance across all four classes.

---

## Project Structure

```
alzheimer-detection/
├── data/
│   └── alzheimer_dataset/       # Download from Kaggle (not tracked by git)
│       ├── train/
│       │   ├── NonDemented/
│       │   ├── VeryMildDemented/
│       │   ├── MildDemented/
│       │   └── ModerateDemented/
│       └── test/
│           └── (same structure)
├── models/                      # Saved .keras model (not tracked by git)
├── notebooks/
│   └── alzheimer_detection.ipynb
├── results/                     # Plots generated after training
│   ├── confusion_matrix.png
│   ├── training_history.png
│   ├── class_distribution.png
│   └── sample_images.png
├── src/
│   ├── eda.py                   # Dataset exploration
│   ├── train.py                 # Full training pipeline
│   └── predict.py               # Inference on new images
├── requirements.txt
└── .gitignore
```

---

## Setup & Usage

### 1. Clone and install dependencies

```bash
git clone https://github.com/your-username/alzheimer-detection.git
cd alzheimer-detection
pip install -r requirements.txt
```

### 2. Download the dataset

Download from Kaggle: [Alzheimer MRI Preprocessed Dataset](https://www.kaggle.com/datasets/sachinkumar413/alzheimer-mri-dataset)

Extract into:
```
data/alzheimer_dataset/train/
data/alzheimer_dataset/test/
```

### 3. Run EDA

```bash
python src/eda.py
```

### 4. Train the model

```bash
python src/train.py
```

### 5. Predict on a new image

```bash
python src/predict.py --image path/to/mri_scan.jpg
```

### 6. Notebook walkthrough

```bash
jupyter notebook notebooks/alzheimer_detection.ipynb
```

---

## Tech Stack

- Python 3.10
- TensorFlow / Keras
- Scikit-learn
- NumPy, Pandas
- Matplotlib, Seaborn
- OpenCV / Pillow

---

## Key Takeaways

- **Accuracy is misleading on imbalanced data** — always evaluate with a confusion matrix and per-class precision/recall
- **Class weights + augmentation** together are more effective than either alone
- **BatchNormalization** significantly stabilised training and reduced epochs needed
- **EarlyStopping + ReduceLROnPlateau** prevented overfitting without manual tuning

---

## Author

**Shifan T**  
[LinkedIn](https://www.linkedin.com/in/shifant/) | [GitHub](https://github.com/shifanthottoli)
