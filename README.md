# Melanoma Detection Using Deep Feature Fusion and Soft Voting Ensemble

## TriFuse-SV — Tri-backbone Feature Fusion with Soft Voting

A deep learning web application for binary classification of dermoscopic skin lesion images as **Benign** or **Malignant**.

---

## Features

| Configuration | Description | Test Accuracy |
|---|---|---|
| **TriFuse-SV** | Fuses features from EfficientNetB0, ResNet50 & VGG16 → StandardScaler → PCA → Soft Voting Ensemble (RF + XGBoost + LR) | 92.40% |
| **EfficientNetB0 + TTA** | Fine-tuned EfficientNetB0 with 4-view Test-Time Augmentation | 93.00% |

---

## Project Structure

```
melanoma-project/
├── app.py                       # Streamlit web application
├── model_utils.py               # Inference & model loading utilities
├── image_validation.py          # Upload file integrity validation
├── test_image_validation.py     # Upload validation tests
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── models/
│   ├── efficientnet_b0_final.pth
│   ├── resnet50.pth
│   ├── vgg16.pth
│   ├── scaler.pkl
│   ├── pca.pkl
│   ├── ensemble.pkl
│   └── class_names.pkl
├── notebook/
│   └── finalmodel.ipynb         # Training notebook
└── sampleimages/                # Test images (benign & malignant)
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the application

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## Usage

1. Navigate to the **Detection** page from the sidebar.
2. Upload one or more images (JPG, JPEG, or PNG). Each file is checked for format, dimensions, and readability.
3. Select a model configuration:
   - **TriFuse-SV Feature Fusion Ensemble**
   - **EfficientNetB0 with Test-Time Augmentation**
4. Click **Analyze Image(s)**.
5. View each file's result and the batch summary on the **Results** page. Rejected files do not enter model inference.
6. Use **Clear Uploaded Images and Start New Session** to clear the selection.

### Image-content validation limitation

The project does not include a trained dermoscopic-image-vs-other-image classifier or a
validation dataset. The upload checks reject unsupported, corrupted, unreadable, or
undersized files, but these technical checks cannot reliably identify landscapes, animals,
documents, or other unrelated content. The app explicitly marks dermoscopic content as
unverified; unrelated but readable images may still reach the existing melanoma models.
Do not treat their output as a valid medical prediction. Adding reliable rejection of
irrelevant content requires a separately trained and evaluated image-content validator.

---

## Architecture

### TriFuse-SV Pipeline

```
Input Image (224×224)
     │
     ├── EfficientNetB0 → 1280-d features
     ├── ResNet50        → 2048-d features
     └── VGG16           → 25088-d features
                │
         Concatenation (28416-d)
                │
         StandardScaler
                │
         PCA (256 components)
                │
         Soft Voting Ensemble
         ├── Random Forest
         ├── XGBoost
         └── Logistic Regression
                │
         Prediction (Benign / Malignant)
```

### EfficientNetB0 + TTA

```
Input Image → 4 Views (Original, H-Flip, V-Flip, 90° Rotate)
     │
     └── EfficientNetB0 (fine-tuned) → Softmax per view
                │
         Average Probabilities
                │
         Prediction (threshold = 0.5)
```

---

## Disclaimer

This application is a **research prototype** developed for academic purposes. It is **not** intended for clinical diagnosis. Always consult a qualified healthcare professional for medical advice.
