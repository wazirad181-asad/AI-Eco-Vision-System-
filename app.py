import os
import io
import base64
import pickle
import cv2
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, jsonify
from train_model import extract_features, build_and_save_model, CATEGORIES

app = Flask(__name__)
MODEL_FILE = "eco_vision_model.pkl"
prev_gray_frame = None

ADVICE = {
    "plastic": {
        "en": "Plastic detected! Empty any liquid, crush the bottle, and place it in the Blue Recycling Bin.",
        "ur": "پلاسٹک کی شناخت ہوئی! بوتل خالی کریں، اسے دبا کر نیلے ری سائیکلنگ ڈبے میں ڈالیں۔",
        "bin": "Blue Recycling Bin (Plastics)",
        "color": "#38bdf8"
    },
    "paper": {
        "en": "Paper or cardboard detected! Keep it dry, flatten boxes, and place in the Green Paper Bin.",
        "ur": "کاغذ یا گتے کی شناخت ہوئی! اسے خشک رکھیں اور سبز کاغذ والے ڈبے میں ڈالیں۔",
        "bin": "Green Paper & Cardboard Bin",
        "color": "#22c55e"
    },
    "glass": {
        "en": "Glass detected! Handle carefully, rinse out residue, and place in the Yellow Glass Bin.",
        "ur": "شیشے کی شناخت ہوئی! احتیاط سے صاف کریں اور پیلے شیشے والے ڈبے میں رکھیں۔",
        "bin": "Yellow Glass Bin",
        "color": "#eab308"
    },
    "metal": {
        "en": "Metal detected! Rinse cans or tins and place them in the Grey Metal Recycling Bin.",
        "ur": "دھات کی شناخت ہوئی! ڈبے کو صاف کریں اور سرمئی دھات والے ڈبے میں ڈالیں۔",
        "bin": "Grey Metal Bin",
        "color": "#cbd5e1"
    },
    "organic": {
        "en": "Organic waste detected! Dispose in the Brown Compost Bin to make natural fertilizer.",
        "ur": "نامیاتی فضلہ کی شناخت ہوئی! اسے بھورے کمپوسٹ ڈبے میں ڈالیں تاکہ کھاد بن سکے۔",
        "bin": "Brown Organic Compost Bin",
        "color": "#fb923c"
    }
}


def decode_base64_to_bgr(data_url):
    """Safely decodes any browser image format (JPG, PNG, WEBP, AVIF) to OpenCV BGR."""
    img_bytes = base64.b64decode(data_url.split(",", 1)[1])
    bgr_img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    if bgr_img is None:
        pil_fallback = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        bgr_img = cv2.cvtColor(np.array(pil_fallback), cv2.COLOR_RGB2BGR)
    return bgr_img


def load_model():
    dummy = Image.new("RGB", (128, 128))
    expected = len(extract_features(dummy))
    if os.path.exists(MODEL_FILE):
        with open(MODEL_FILE, "rb") as f:
            m = pickle.load(f)
        if getattr(m, "n_features_in_", None) == expected:
            return m
    m, _ = build_and_save_model(MODEL_FILE)
    return m


model = load_model()


def detect_moving_object(bgr_img):
    """Tracks moving object in live webcam only."""
    global prev_gray_frame
    h, w, _ = bgr_img.shape
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY), (15, 15), 0)

    if prev_gray_frame is not None and prev_gray_frame.shape == gray.shape:
        diff = cv2.absdiff(prev_gray_frame, gray)
        _, thresh = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
        thresh = cv2.dilate(thresh, None, iterations=3)
        prev_gray_frame = cv2.addWeighted(prev_gray_frame, 0.7, gray, 0.3, 0)
    else:
        prev_gray_frame = gray
        return None

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_box = None
    max_area = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > (w * h * 0.04):
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw < w * 0.88 and bh < h * 0.88 and area > max_area:
                max_area = area
                best_box = (x, y, bw, bh)

    return best_box


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/track", methods=["POST"])
def track():
    bgr_img = decode_base64_to_bgr(request.json["image"])
    h, w, _ = bgr_img.shape
    box = detect_moving_object(bgr_img)

    if box is None:
        return jsonify({"found": False})
    x, y, bw, bh = box
    return jsonify({"found": True, "box": {"x": x / w, "y": y / h, "w": bw / w, "h": bh / h}})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    bgr_img = decode_base64_to_bgr(data["image"])
    h, w, _ = bgr_img.shape

    box_data = data.get("box")

    if box_data and box_data["w"] > 0.15 and box_data["h"] > 0.15:
        x = int(box_data["x"] * w)
        y = int(box_data["y"] * h)
        bw = int(box_data["w"] * w)
        bh = int(box_data["h"] * h)
        target_bgr = bgr_img[max(0, y):min(h, y + bh), max(0, x):min(w, x + bw)]
    else:
        x, y, bw, bh = int(w * 0.12), int(h * 0.12), int(w * 0.76), int(h * 0.76)
        target_bgr = bgr_img

    pil_img = Image.fromarray(cv2.cvtColor(target_bgr, cv2.COLOR_BGR2RGB))
    feat = extract_features(pil_img).reshape(1, -1)
    probs = model.predict_proba(feat)[0]

    best_idx = int(np.argmax(probs))
    label = CATEGORIES[best_idx]
    confidence = round(float(probs[best_idx]) * 100, 1)

    annotated = bgr_img.copy()
    cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (34, 197, 94), 4)
    _, buffer = cv2.imencode(".jpg", annotated)
    annotated_b64 = "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")

    return jsonify({
        "label": label,
        "confidence": confidence,
        "annotated_image": annotated_b64,
        "all_probs": {CATEGORIES[i]: round(float(probs[i]) * 100, 1) for i in range(len(CATEGORIES))},
        "advice": ADVICE[label]
    })


@app.route("/retrain", methods=["POST"])
def retrain():
    global model
    model, count = build_and_save_model(MODEL_FILE)
    return jsonify({"message": f"Model retrained cleanly on {count} image samples!"})


if __name__ == "__main__":
    print("\n🚀 AI Eco Vision Studio running at: http://127.0.0.1:5000\n")
    app.run(debug=True)