"""
model_utils.py – Inference utilities for TriFuse-SV Melanoma Detection
======================================================================

Provides model loading, feature extraction, and prediction functions
for two configurations:
  1. TriFuse-SV Feature Fusion Ensemble
  2. EfficientNetB0 with Test-Time Augmentation (TTA)
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import joblib
import warnings
import os

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Image preprocessing (ImageNet normalization)
# ---------------------------------------------------------------------------
_preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def preprocess_image(pil_image: Image.Image) -> torch.Tensor:
    """Convert a PIL image to a preprocessed tensor (1, 3, 224, 224)."""
    if not isinstance(pil_image, Image.Image):
        raise TypeError(f"Expected PIL Image, received {type(pil_image).__name__}")
    img = pil_image.convert("RGB")
    tensor = _preprocess(img)
    return tensor.unsqueeze(0)  # add batch dimension (1, 3, 224, 224)


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------

def _build_efficientnet_classifier(state_dict_path: str, device: torch.device):
    """Reconstruct the fine-tuned EfficientNetB0 with 2-class head."""
    if not os.path.exists(state_dict_path):
        raise FileNotFoundError(f"Model checkpoint not found: {state_dict_path}")
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 2),
    )
    sd = torch.load(state_dict_path, map_location=device, weights_only=False)
    model.load_state_dict(sd)
    model.to(device).eval()
    return model


def _build_efficientnet_extractor(classifier_model):
    """Create a feature extractor from the fine-tuned EfficientNetB0.
    Replaces the classifier with Identity to get 1280-dim features."""
    import copy
    extractor = copy.deepcopy(classifier_model)
    extractor.classifier = nn.Identity()
    extractor.eval()
    for p in extractor.parameters():
        p.requires_grad = False
    return extractor


def _build_resnet50_extractor(state_dict_path: str, device: torch.device):
    """Load ResNet50 as a feature extractor (fc = Identity → 2048-dim).
    The saved state_dict was produced with fc=Identity, so it has no fc keys."""
    if not os.path.exists(state_dict_path):
        raise FileNotFoundError(f"Model checkpoint not found: {state_dict_path}")
    model = models.resnet50(weights=None)
    model.fc = nn.Identity()
    sd = torch.load(state_dict_path, map_location=device, weights_only=False)
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def _build_vgg16_extractor(state_dict_path: str, device: torch.device):
    """Load VGG16 as a feature extractor (classifier = Identity → 25088-dim).
    The saved state_dict contains the trained/pretrained 'features.*' weights."""
    if not os.path.exists(state_dict_path):
        raise FileNotFoundError(f"Model checkpoint not found: {state_dict_path}")
    model = models.vgg16(weights=None)
    model.classifier = nn.Identity()
    sd = torch.load(state_dict_path, map_location=device, weights_only=False)
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


# ---------------------------------------------------------------------------
# Model loading (call once, cache with Streamlit)
# ---------------------------------------------------------------------------

def load_all_models(model_dir: str = "models") -> dict:
    """Load and validate all model artifacts, returning a dictionary.

    Raises FileNotFoundError or ValueError if an artifact is missing or invalid.
    """
    device = torch.device("cpu")

    required_files = {
        "eff": ("efficientnet_b0_final.pth", "EfficientNetB0 fine-tuned weights"),
        "res": ("resnet50.pth", "ResNet50 feature extractor weights"),
        "vgg": ("vgg16.pth", "VGG16 feature extractor weights"),
        "scaler": ("scaler.pkl", "StandardScaler feature normalization"),
        "pca": ("pca.pkl", "PCA dimensionality reduction"),
        "ensemble": ("ensemble.pkl", "Soft Voting Ensemble classifier"),
        "class_names": ("class_names.pkl", "Class labels mapping"),
    }

    # Verify all required files exist
    missing = []
    paths = {}
    for key, (filename, desc) in required_files.items():
        p = os.path.join(model_dir, filename)
        if not os.path.exists(p):
            missing.append(f"{filename} ({desc}) at {p}")
        paths[key] = p

    if missing:
        raise FileNotFoundError(
            f"Missing required model artifact(s):\n" + "\n".join(f" - {m}" for m in missing)
        )

    # 1. Load CNN models
    efficientnet_cls = _build_efficientnet_classifier(paths["eff"], device)
    efficientnet_ext = _build_efficientnet_extractor(efficientnet_cls)
    resnet50_ext = _build_resnet50_extractor(paths["res"], device)
    vgg16_ext = _build_vgg16_extractor(paths["vgg"], device)

    # 2. Load Scikit-learn / XGBoost serialized artifacts
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scaler = joblib.load(paths["scaler"])
        pca = joblib.load(paths["pca"])
        ensemble = joblib.load(paths["ensemble"])
        class_names = list(joblib.load(paths["class_names"]))

    # Validate artifacts integrity
    if not hasattr(scaler, "transform"):
        raise ValueError("scaler.pkl does not provide a valid transform() method.")
    if not hasattr(pca, "transform"):
        raise ValueError("pca.pkl does not provide a valid transform() method.")
    if not hasattr(ensemble, "predict_proba"):
        raise ValueError("ensemble.pkl does not provide a valid predict_proba() method.")

    if "malignant" not in class_names or "benign" not in class_names:
        raise ValueError(f"class_names must contain 'benign' and 'malignant'. Found: {class_names}")

    return {
        "device": device,
        "efficientnet_cls": efficientnet_cls,
        "efficientnet_ext": efficientnet_ext,
        "resnet50_ext": resnet50_ext,
        "vgg16_ext": vgg16_ext,
        "scaler": scaler,
        "pca": pca,
        "ensemble": ensemble,
        "class_names": class_names,  # ['benign', 'malignant']
    }


# ---------------------------------------------------------------------------
# Configuration 1: TriFuse-SV Feature Fusion Ensemble
# ---------------------------------------------------------------------------

def predict_trifuse(pil_image: Image.Image, models_dict: dict) -> dict:
    """Run the complete TriFuse-SV inference pipeline and return prediction details."""
    start = time.time()
    device = models_dict["device"]
    input_tensor = preprocess_image(pil_image).to(device)

    class_names = models_dict["class_names"]
    mal_idx = class_names.index("malignant")
    ben_idx = class_names.index("benign")

    # Step 1: Deep Feature Extraction from three backbones
    with torch.no_grad():
        eff_features = models_dict["efficientnet_ext"](input_tensor)   # (1, 1280)
        res_features = models_dict["resnet50_ext"](input_tensor)       # (1, 2048)
        vgg_features = models_dict["vgg16_ext"](input_tensor)          # (1, 25088)

    eff_np = eff_features.cpu().numpy()
    res_np = res_features.cpu().numpy()
    vgg_np = vgg_features.cpu().numpy()

    # Step 2: Feature Fusion (concatenation)
    fused = np.concatenate([eff_np, res_np, vgg_np], axis=1)  # (1, 28416)
    fused_dim = fused.shape[1]

    # Step 3: Feature Standardization
    scaled = models_dict["scaler"].transform(fused)

    # Step 4: Dimensionality Reduction via PCA
    pca_features = models_dict["pca"].transform(scaled)  # (1, 256)

    # Step 5: Soft Voting Ensemble Prediction
    probabilities = models_dict["ensemble"].predict_proba(pca_features)[0]  # shape (2,)

    mal_prob = float(probabilities[mal_idx])
    ben_prob = float(probabilities[ben_idx])

    # Step 6: Decision Rule (threshold = 0.50)
    prediction = "MALIGNANT" if mal_prob >= 0.5 else "BENIGN"
    confidence = mal_prob if prediction == "MALIGNANT" else ben_prob

    elapsed = time.time() - start

    return {
        "prediction": prediction,
        "malignant_prob": mal_prob,
        "benign_prob": ben_prob,
        "confidence": confidence,
        "processing_time": elapsed,
        "fused_dim": fused_dim,
        "pca_dim": pca_features.shape[1],
        "backbone_dims": {
            "EfficientNetB0": int(eff_np.shape[1]),
            "ResNet50": int(res_np.shape[1]),
            "VGG16": int(vgg_np.shape[1]),
        },
        "model_name": "TriFuse-SV Feature Fusion Ensemble",
    }


# ---------------------------------------------------------------------------
# Configuration 2: EfficientNetB0 with Test-Time Augmentation
# ---------------------------------------------------------------------------

def predict_tta(pil_image: Image.Image, models_dict: dict) -> dict:
    """Run EfficientNetB0 + Test-Time Augmentation and return prediction details."""
    start = time.time()
    device = models_dict["device"]
    model = models_dict["efficientnet_cls"]

    class_names = models_dict["class_names"]
    mal_idx = class_names.index("malignant")
    ben_idx = class_names.index("benign")

    img = pil_image.convert("RGB").resize((224, 224))

    # Four TTA views
    augmentations = {
        "Original": img,
        "Horizontal Flip": img.transpose(Image.FLIP_LEFT_RIGHT),
        "Vertical Flip": img.transpose(Image.FLIP_TOP_BOTTOM),
        "90° Rotation": img.transpose(Image.ROTATE_90),
    }

    individual_probs = {}
    prob_sum = np.zeros(2)

    normalize = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    with torch.no_grad():
        for name, aug_img in augmentations.items():
            tensor = normalize(aug_img).unsqueeze(0).to(device)
            logits = model(tensor)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            individual_probs[name] = {
                "malignant": float(probs[mal_idx]),
                "benign": float(probs[ben_idx]),
            }
            prob_sum += probs

    avg_probs = prob_sum / len(augmentations)
    mal_prob = float(avg_probs[mal_idx])
    ben_prob = float(avg_probs[ben_idx])

    prediction = "MALIGNANT" if mal_prob >= 0.5 else "BENIGN"
    confidence = mal_prob if prediction == "MALIGNANT" else ben_prob

    elapsed = time.time() - start

    return {
        "prediction": prediction,
        "malignant_prob": mal_prob,
        "benign_prob": ben_prob,
        "confidence": confidence,
        "processing_time": elapsed,
        "individual_probs": individual_probs,
        "model_name": "EfficientNetB0 with Test-Time Augmentation",
    }
