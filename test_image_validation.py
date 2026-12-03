import io
import os
import tempfile
import unittest

from PIL import Image
import torch
import torch.nn as nn
from torchvision import models

from image_validation import (
    INVALID_DERMOSCOPIC_MESSAGE,
    VALIDATOR_MISSING_MESSAGE,
    validate_and_predict,
    validate_image_bytes,
)


def make_image_bytes(image_format="JPEG"):
    image = Image.new("RGB", (64, 64), color=(120, 80, 60))
    output = io.BytesIO()
    image.save(output, format=image_format)
    return output.getvalue()


def make_small_image_bytes():
    image = Image.new("RGB", (16, 16), color=(120, 80, 60))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def save_dummy_validator(path: str, positive_bias: float):
    """Save a MobileNetV2 validator checkpoint with deterministic class bias."""
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 2),
    )
    with torch.no_grad():
        model.classifier[1].weight.zero_()
        # Class 0 = non_dermoscopic, Class 1 = dermoscopic
        model.classifier[1].bias.copy_(torch.tensor([0.0, positive_bias]))
    torch.save(model.state_dict(), path)


class ImageValidationTests(unittest.TestCase):
    def test_readable_jpeg_and_png_are_loaded_as_rgb(self):
        for image_format, filename in (("JPEG", "lesion.jpg"), ("PNG", "lesion.png")):
            with self.subTest(image_format=image_format):
                result = validate_image_bytes(make_image_bytes(image_format), filename)
                self.assertTrue(result.is_valid)
                self.assertEqual(result.image.mode, "RGB")

    def test_corrupt_and_mismatched_uploads_are_rejected(self):
        self.assertFalse(validate_image_bytes(b"not an image", "photo.jpg").is_valid)
        mismatch = validate_image_bytes(make_image_bytes("JPEG"), "photo.png")
        self.assertFalse(mismatch.is_valid)
        self.assertFalse(validate_image_bytes(make_image_bytes(), "photo.gif").is_valid)
        self.assertFalse(validate_image_bytes(make_small_image_bytes(), "tiny.png").is_valid)

    def test_missing_validator_allows_technically_valid_image(self):
        calls = []
        validation, prediction = validate_and_predict(
            make_image_bytes(),
            "lesion.jpg",
            lambda image: calls.append(image) or "BENIGN",
            validator_model_path="models/nonexistent_validator.pth",
        )
        self.assertTrue(validation.is_valid)
        self.assertEqual(prediction, "BENIGN")
        self.assertEqual(len(calls), 1)

    def test_non_dermoscopic_prediction_is_rejected_before_classifier(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            val_path = os.path.join(tmpdir, "validator.pth")
            save_dummy_validator(val_path, positive_bias=-10.0)
            calls = []
            validation, prediction = validate_and_predict(
                make_image_bytes(),
                "animal.jpg",
                lambda image: calls.append(image) or "MALIGNANT",
                validator_model_path=val_path,
            )
            self.assertFalse(validation.is_valid)
            self.assertEqual(validation.error, INVALID_DERMOSCOPIC_MESSAGE)
            self.assertIsNone(prediction)
            self.assertEqual(calls, [])

    def test_dermoscopic_prediction_passes_to_classifier(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            val_path = os.path.join(tmpdir, "validator.pth")
            save_dummy_validator(val_path, positive_bias=10.0)
            calls = []
            validation, prediction = validate_and_predict(
                make_image_bytes(),
                "lesion.jpg",
                lambda image: calls.append(image) or "BENIGN",
                validator_model_path=val_path,
            )
            self.assertTrue(validation.is_valid)
            self.assertEqual(prediction, "BENIGN")
            self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
