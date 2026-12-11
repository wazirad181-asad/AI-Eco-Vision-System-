import os
import pickle
import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
import torch.nn as nn
from torchvision import models, transforms
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

DATA_DIR = "Photos"
CATEGORIES = ["plastic", "paper", "glass", "metal", "organic"]

# Load lightweight offline MobileNetV2 as a frozen visual feature extractor (1,280 features)
_weights = models.MobileNet_V2_Weights.DEFAULT
_backbone = models.mobilenet_v2(weights=_weights)
_backbone.classifier = nn.Identity()  # Remove final 1000-class head; keep 1280-D visual embeddings
_backbone.eval()

_preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def extract_features(image):
    """Extracts a 1,280-dimensional deep visual fingerprint using MobileNetV2."""
    img = image.convert("RGB")
    tensor = _preprocess(img).unsqueeze(0)
    with torch.no_grad():
        embedding = _backbone(tensor).squeeze(0).numpy()
    return embedding


def augment_image(img):
    """Creates 6 variations per photo so the Scikit-Learn classifier generalizes cleanly."""
    w, h = img.size
    crop = img.crop((int(w * 0.06), int(h * 0.06), int(w * 0.94), int(h * 0.94))).resize((w, h))
    return [
        img,
        ImageOps.mirror(img),
        crop,
        ImageEnhance.Brightness(img).enhance(0.88),
        ImageEnhance.Brightness(img).enhance(1.12),
        ImageEnhance.Contrast(img).enhance(1.15),
    ]


def load_dataset():
    X, y = [], []
    for idx, cat in enumerate(CATEGORIES):
        folder = os.path.join(DATA_DIR, cat)
        if not os.path.exists(folder):
            continue
        for fname in os.listdir(folder):
            if fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                try:
                    with Image.open(os.path.join(folder, fname)) as img:
                        for aug in augment_image(img):
                            X.append(extract_features(aug))
                            y.append(idx)
                except Exception as e:
                    print(f"Skipping {fname}: {e}")
    return np.array(X), np.array(y)


def build_and_save_model(model_path="eco_vision_model.pkl"):
    X, y = load_dataset()
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", random_state=42)
    )
    model.fit(X, y)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    return model, len(X)


if __name__ == "__main__":
    _, count = build_and_save_model()
    print(f"Done! Trained Transfer Learning + Scikit-Learn model on {count} samples.")