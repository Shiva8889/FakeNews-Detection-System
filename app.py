"""
app.py
======
Flask backend for the Fake News Detection System.

Endpoints:
  GET  /            → serves index.html
  POST /predict     → classifies text / PDF / image
  POST /predict-csv → batch-classifies every row in a CSV file

Run:
  python app.py
"""

import os
import pickle
import logging

from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename

from utils.preprocess import clean_text
from utils.pdf_reader import extract_text_from_pdf
from utils.ocr import extract_text_from_image
from utils.csv_reader import extract_rows_from_csv

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH     = os.path.join(BASE_DIR, "model.pkl")
VEC_PATH       = os.path.join(BASE_DIR, "vectorizer.pkl")
UPLOAD_FOLDER  = os.path.join(BASE_DIR, "uploads")
ALLOWED_EXT    = {"pdf", "jpg", "jpeg", "png", "csv"}
MAX_MB         = 100

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ──────────────────────────────────────────────
# App initialisation
# ──────────────────────────────────────────────
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Load ML model
# ──────────────────────────────────────────────
model      = None
vectorizer = None

def load_model():
    """Load model and vectorizer from disk (if available)."""
    global model, vectorizer
    if os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH):
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        with open(VEC_PATH, "rb") as f:
            vectorizer = pickle.load(f)
        logger.info("Model and vectorizer loaded successfully.")
    else:
        logger.warning(
            "model.pkl or vectorizer.pkl not found. "
            "Run train_model.py first, then restart the server."
        )

load_model()

# ──────────────────────────────────────────────
# Helper utilities
# ──────────────────────────────────────────────
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def classify(text: str) -> dict:
    """
    Run the trained model on cleaned text and return a result dict.

    Returns
    -------
    dict with keys:
        prediction  : "Fake" | "Real"
        confidence  : float (0.0 – 1.0)
        label       : 0 | 1
    """
    if model is None or vectorizer is None:
        raise RuntimeError(
            "Model not loaded. Please run train_model.py and restart the server."
        )

    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Extracted text is empty after preprocessing.")

    vec = vectorizer.transform([cleaned])
    label = int(model.predict(vec)[0])           # 0 = Fake, 1 = Real
    proba = model.predict_proba(vec)[0][label]   # confidence for predicted class

    return {
        "prediction": "Real" if label == 1 else "Fake",
        "confidence": round(float(proba), 4),
        "label": label,
    }


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts:
      • JSON body: { "text": "…" }
      • Multipart form: file field named "file"

    Returns JSON:
      { "prediction": "Fake"|"Real",
        "confidence": 0.93,
        "extracted_text": "…" (first 500 chars) }
    """
    # ── 1. Determine input type ──────────────────
    if request.is_json:
        # ── Text input ───────────────────────────
        data = request.get_json(silent=True) or {}
        raw_text = (data.get("text") or "").strip()
        if not raw_text:
            return jsonify({"error": "No text provided."}), 400

        try:
            result = classify(raw_text)
            result["extracted_text"] = raw_text[:500]
            return jsonify(result)
        except (ValueError, RuntimeError) as exc:
            return jsonify({"error": str(exc)}), 422

    # ── 2. File upload ───────────────────────────
    if "file" not in request.files:
        return jsonify({"error": "No file or text provided."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": "Invalid file type. Allowed: PDF, JPG, PNG, CSV."
        }), 415

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(file_path)

    try:
        ext = filename.rsplit(".", 1)[1].lower()

        # ── CSV → redirect to batch handler ───────
        if ext == "csv":
            return _handle_csv_batch(file_path)

        # ── PDF ──────────────────────────────────
        if ext == "pdf":
            try:
                raw_text = extract_text_from_pdf(file_path)
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 422

        # ── Image ─────────────────────────────────
        else:
            try:
                raw_text = extract_text_from_image(file_path)
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 422

        result = classify(raw_text)
        result["extracted_text"] = raw_text[:500]
        return jsonify(result)

    except (ValueError, RuntimeError) as exc:
        return jsonify({"error": str(exc)}), 422
    finally:
        # Clean up uploaded file after processing
        if os.path.exists(file_path):
            os.remove(file_path)


@app.route("/predict-csv", methods=["POST"])
def predict_csv():
    """
    Dedicated batch endpoint for CSV files.

    Accepts multipart/form-data with a 'file' field containing a .csv.
    Returns:
      {
        "total": 120,
        "fake_count": 45,
        "real_count": 75,
        "accuracy": 0.91,        # only if CSV has a 'label' column
        "rows": [
          { "index": 1, "prediction": "Real", "confidence": 0.94, "snippet": "…" },
          …
        ]
      }
    """
    if "file" not in request.files:
        return jsonify({"error": "No file provided."}), 400

    file = request.files["file"]
    if file.filename == "" or not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Please upload a .csv file."}), 400

    filename  = secure_filename(file.filename)
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(file_path)

    try:
        return _handle_csv_batch(file_path)
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


def _handle_csv_batch(file_path: str):
    """Shared helper — classify every row in a CSV and return batch results."""
    try:
        rows = extract_rows_from_csv(file_path)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 422

    if model is None or vectorizer is None:
        return jsonify({
            "error": "Model not loaded. Please run train_model.py and restart the server."
        }), 503

    results      = []
    correct      = 0
    has_labels   = False
    fake_count   = 0
    real_count   = 0

    for row in rows:
        try:
            res = classify(row["text"])
        except ValueError:
            res = {"prediction": "Error", "confidence": 0.0, "label": -1}

        if res["prediction"] == "Real":
            real_count += 1
        elif res["prediction"] == "Fake":
            fake_count += 1

        # Ground-truth accuracy tracking
        if row["label"] is not None:
            has_labels = True
            if res["label"] == row["label"]:
                correct += 1

        results.append({
            "index":      row["index"],
            "prediction": res["prediction"],
            "confidence": res["confidence"],
            "snippet":    row["text"][:120].strip(),
        })

    total    = len(results)
    accuracy = round(correct / total, 4) if has_labels and total > 0 else None

    return jsonify({
        "total":      total,
        "fake_count": fake_count,
        "real_count": real_count,
        "accuracy":   accuracy,
        "rows":       results,
    })


@app.route("/health")
def health():
    """Simple health-check endpoint."""
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
    })


# ──────────────────────────────────────────────
# Model stats
# ──────────────────────────────────────────────
STATS_PATH = os.path.join(BASE_DIR, "model_stats.json")


@app.route("/model-stats")
def model_stats():
    """
    Returns the saved training statistics from model_stats.json.
    Includes accuracy, per-class metrics, and manual test predictions.
    """
    if not os.path.exists(STATS_PATH):
        return jsonify({"error": "model_stats.json not found. Run train_model.py first."}), 404

    try:
        with open(STATS_PATH, "r") as f:
            import json
            stats = json.load(f)
        return jsonify(stats)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
