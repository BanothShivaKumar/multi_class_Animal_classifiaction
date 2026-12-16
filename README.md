# 🐾 Multi-Class Animal Classification

A deep learning–based image classification project that identifies **90 animal species** from images using **Transfer Learning with MobileNetV2** in TensorFlow/Keras.

---

## 📌 Project Description

This project solves a 90-class animal image classification problem using Convolutional Neural Networks (CNNs) and transfer learning. Given an input image of an animal, the trained model (`MCAR.keras`) predicts the corresponding species label.

The notebook demonstrates:
- Automated dataset download via `kagglehub`
- Image preprocessing, normalization, and train/validation splitting (`ImageDataGenerator`)
- Transfer learning feature extraction with **MobileNetV2**
- Training, loss/accuracy visualization, and model evaluation
- Single-image inference with the saved Keras model

---

## 🎯 Objectives

- Build a transfer-learning CNN model for 90-class animal image classification.
- Accurately classify images across 90 distinct animal categories.
- Visualize training vs. validation accuracy and loss curves.
- Save and reload the trained model (`MCAR.keras`) for single-image prediction.

---

## ✨ Key Features

- ✔ **90-class** animal species classification
- ✔ **MobileNetV2** pretrained on ImageNet as a frozen feature extractor
- ✔ Custom classification head (`GlobalAveragePooling2D` → `Dense(1024, ReLU)` → `Dropout(0.5)` → `Dense(90, Softmax)`)
- ✔ Automated dataset fetching via `kagglehub`
- ✔ Model persistence (`MCAR.keras`) and single-image prediction helper (`predict_animal`)

---

## 🛠️ Tech Stack

| Category | Technology |
| --- | --- |
| Language | Python |
| Deep Learning | TensorFlow / Keras (`MobileNetV2`) |
| Environment | Jupyter Notebook |
| Libraries | NumPy, Matplotlib, Scikit-learn, `kagglehub` |
| Dataset | [Animal Image Dataset (90 Different Animals)](https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals) |

---

## 📂 Project Structure

```text
multi_class_Animal_classifiaction/
├── multi_class_Animal/
│   ├── multi_animals.ipynb    # Full training, evaluation, and inference notebook
│   └── Aicete ppt.pptx        # Project presentation
└── README.md                  # Project documentation
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/BanothShivaKumar/multi_class_Animal_classifiaction.git
cd multi_class_Animal_classifiaction
```

### 2. Create and Activate a Virtual Environment

```bash
# Create environment
python -m venv venv

# Activate (Linux / macOS)
source venv/bin/activate

# Activate (Windows PowerShell)
venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install tensorflow numpy matplotlib scikit-learn kagglehub jupyter
```

---

## 📊 Dataset Preparation

The notebook downloads the **90-class Animal Image Dataset** (`iamsouravbanerjee/animal-image-dataset-90-different-animals`) automatically using `kagglehub`:

```python
import kagglehub

path = kagglehub.dataset_download("iamsouravbanerjee/animal-image-dataset-90-different-animals")
```

- **Total classes:** 90 (`antelope`, `badger`, `bat`, `bear`, ..., `zebra`)
- **Image size:** `224 × 224`
- **Batch size:** `64`
- **Split (`validation_split=0.1`):**
  - Training images: **4,860**
  - Validation images: **540**

---

## 🧠 Model Architecture & Training

Open `multi_class_Animal/multi_animals.ipynb` in Jupyter Notebook / VS Code and run the cells in order:

- **Base Model:** `MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))` (`trainable = False`)
- **Custom Head:**
  - `GlobalAveragePooling2D()`
  - `Dense(1024, activation='relu')`
  - `Dropout(0.5)`
  - `Dense(90, activation='softmax')`
- **Optimizer:** `Adam(learning_rate=0.0001)`
- **Loss:** `categorical_crossentropy`
- **Epochs:** `20`
- **Saved Model:** `MCAR.keras`

---

## 🧪 Evaluation & Results

Evaluated on the validation generator (`540` images across `90` classes):

| Metric | Value |
| --- | --- |
| Validation Accuracy | **85.37%** (`0.8537`) |
| Validation Loss | **0.6034** |

### Single-Image Inference

The notebook includes a `predict_animal(img_path)` helper that loads `MCAR.keras`, normalizes an input image to `224 × 224`, displays the image, and prints the predicted animal class.

---

## 🔮 Future Enhancements

- Fine-tune upper layers of MobileNetV2 or benchmark EfficientNet / ResNet architectures.
- Add stronger data augmentation (random flips, rotations, color jitter).
- Compute per-class precision, recall, F1-score, and confusion matrix across all 90 classes.
- Build a web interface (Streamlit, Flask, or FastAPI) for live image uploads and predictions.

---

## 📄 License

This project is licensed under the MIT License — free to use for educational and research purposes.

---

## 🙌 Acknowledgements

- [Animal Image Dataset (90 Different Animals)](https://www.kaggle.com/datasets/iamsouravbanerjee/animal-image-dataset-90-different-animals) on Kaggle
- TensorFlow & Keras documentation
- Open-source deep learning community
