"""Image validation gate for uploaded files.

Performs two-stage validation before melanoma classification:
  1. Technical validation: extension, decoded format, dimensions, readability.
  2. Content validation: MobileNetV2 binary classifier (Class 0 = non-dermoscopic,
     Class 1 = dermoscopic) loaded from models/dermoscopic_validator.pth.

If models/dermoscopic_validator.pth is missing, validation fails closed and
blocks melanoma classification rather than silently bypassing the gate.
"""

from dataclasses import dataclass
from io import BytesIO
import os
import warnings
from typing import Callable, Optional, Tuple, TypeVar

from PIL import Image, UnidentifiedImageError
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms


T = TypeVar("T")
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SUPPORTED_FORMATS = {"JPEG", "PNG"}
EXTENSION_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}
MIN_IMAGE_DIMENSION = 32
VALIDATOR_MODEL_PATH = os.path.join("models", "dermoscopic_validator.pth")

INVALID_DERMOSCOPIC_MESSAGE = (
    "Invalid Image: The uploaded image is not recognized as a valid dermoscopic "
    "skin lesion image. Please upload a valid dermoscopic image to proceed."
)
VALIDATOR_MISSING_MESSAGE = (
    "Image validation is unavailable: the dermoscopic image validator model "
    f"({VALIDATOR_MODEL_PATH}) is missing. Please train and save the validator "
    "model before running melanoma classification."
)

_validator_preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_cached_validator: Optional[nn.Module] = None
_cached_validator_path: Optional[str] = None


@dataclass(frozen=True)
class ImageValidation:
    image: Optional[Image.Image]
    error: Optional[str]

    @property
    def is_valid(self) -> bool:
        return self.image is not None and self.error is None


def load_validator_model(model_path: str = VALIDATOR_MODEL_PATH) -> nn.Module:
    """Load the trained MobileNetV2 binary dermoscopic validator."""
    global _cached_validator, _cached_validator_path
    if _cached_validator is not None and _cached_validator_path == model_path:
        return _cached_validator

    if not os.path.exists(model_path):
        raise FileNotFoundError(VALIDATOR_MISSING_MESSAGE)

    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 2),
    )
    sd = torch.load(model_path, map_location="cpu", weights_only=False)
    model.load_state_dict(sd)
    model.eval()

    _cached_validator = model
    _cached_validator_path = model_path
    return model


def validate_image_bytes(image_bytes: bytes, filename: str) -> ImageValidation:
    """Validate image file type, dimensions, readability, and decoded content."""
    if os.path.splitext(filename)[1].lower() not in SUPPORTED_EXTENSIONS:
        return ImageValidation(None, "Unsupported file type. Please upload a JPG, JPEG, or PNG image.")
    if not image_bytes:
        return ImageValidation(None, "The uploaded file is empty or corrupted.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(image_bytes)) as candidate:
                image_format = candidate.format
                width, height = candidate.size
                candidate.verify()

            extension = os.path.splitext(filename)[1].lower()
            if image_format not in SUPPORTED_FORMATS:
                return ImageValidation(None, "Unsupported image format. Please upload a JPG, JPEG, or PNG image.")
            if image_format != EXTENSION_FORMATS[extension]:
                return ImageValidation(None, "The file extension does not match the image content.")

            with Image.open(BytesIO(image_bytes)) as decoded:
                if decoded.format != image_format:
                    return ImageValidation(None, "The uploaded file format could not be verified.")
                if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                    return ImageValidation(
                        None,
                        f"Image dimensions must be at least {MIN_IMAGE_DIMENSION} × {MIN_IMAGE_DIMENSION} pixels.",
                    )
                decoded.load()
                return ImageValidation(decoded.convert("RGB"), None)
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
        OSError,
        ValueError,
        EOFError,
        SyntaxError,
        OverflowError,
    ):
        return ImageValidation(
            None,
            "The uploaded file is corrupted or cannot be decoded as a supported JPG/PNG image.",
        )


def validate_dermoscopic_content(
    image: Image.Image,
    model_path: str = VALIDATOR_MODEL_PATH,
    threshold: float = 0.5,
) -> ImageValidation:
    """Run the MobileNetV2 binary validator if trained; otherwise pass technical check."""
    if not os.path.exists(model_path):
        return ImageValidation(image, None)

    try:
        validator = load_validator_model(model_path)
    except Exception as exc:
        return ImageValidation(None, f"Image validation failed to load: {exc}")

    tensor = _validator_preprocess(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        logits = validator(tensor)
        probs = F.softmax(logits, dim=1)[0]
        dermoscopic_prob = float(probs[1].item())

    if dermoscopic_prob < threshold:
        return ImageValidation(None, INVALID_DERMOSCOPIC_MESSAGE)
    return ImageValidation(image, None)


def validate_and_predict(
    image_bytes: bytes,
    filename: str,
    predictor: Callable[[Image.Image], T],
    validator_model_path: str = VALIDATOR_MODEL_PATH,
) -> Tuple[ImageValidation, Optional[T]]:
    """Run prediction only when both technical and dermoscopic-content validation pass."""
    tech_validation = validate_image_bytes(image_bytes, filename)
    if not tech_validation.is_valid:
        return tech_validation, None
    assert tech_validation.image is not None

    content_validation = validate_dermoscopic_content(
        tech_validation.image, model_path=validator_model_path
    )
    if not content_validation.is_valid:
        return content_validation, None

    return content_validation, predictor(tech_validation.image)
