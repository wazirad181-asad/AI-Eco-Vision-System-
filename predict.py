import os
import sys
import pickle
import numpy as np
from PIL import Image
import tkinter as tk
from tkinter import filedialog
from sklearn.ensemble import RandomForestClassifier
from train_model import extract_features, load_dataset, CATEGORIES

MODEL_FILE = "eco_vision_model.pkl"


def train_and_save():
    """Automatically builds and saves a fresh model if missing or out of date."""
    print("Training fresh model on Photos folder...")
    X, y = load_dataset()
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X, y)
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)
    return model


def load_safe_model(expected_features):
    """Loads saved model, or auto-retrains if feature count ever changed."""
    if not os.path.exists(MODEL_FILE):
        return train_and_save()
    with open(MODEL_FILE, "rb") as f:
        model = pickle.load(f)
    if getattr(model, "n_features_in_", None) != expected_features:
        return train_and_save()
    return model


def best_label(probs):
    """Finds the highest probability label (fixed version of Part C3)."""
    best = 0
    for i in range(1, len(probs)):
        if probs[i] > probs[best]:
            best = i
    return CATEGORIES[best], probs[best] * 100


def predict_image(image_path):
    with Image.open(image_path) as img:
        feat = extract_features(img).reshape(1, -1)

    model = load_safe_model(feat.shape[1])
    probs = model.predict_proba(feat)[0]
    label, confidence = best_label(probs)

    print(f"\nImage: {os.path.basename(image_path)}")
    print(f"Prediction: {label.upper()} ({confidence:.1f}% confident)")
    print("All probabilities:", {CATEGORIES[i]: f"{probs[i]*100:.1f}%" for i in range(len(CATEGORIES))})


def pick_files_popup():
    """Opens a clean Windows file picker so you can select 1 or more photos during a live demo."""
    root = tk.Tk()
    root.withdraw()
    paths = filedialog.askopenfilenames(
        title="Select Waste Photo(s) to Classify",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.webp")]
    )
    return list(paths)


if __name__ == "__main__":
    # Works with command-line path(s) OR opens a Windows file picker if no path is typed
    targets = sys.argv[1:] if len(sys.argv) > 1 else pick_files_popup()
    if not targets:
        print("No image selected.")
    else:
        for path in targets:
            predict_image(path)