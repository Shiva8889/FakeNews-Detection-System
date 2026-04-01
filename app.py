import os
import json
import pickle
import logging
import time
import traceback
from logging.handlers import RotatingFileHandler
from datetime import datetime

from flask import Flask, request, jsonify, render_template, redirect, url_for, g
from flask_login import LoginManager, current_user
from werkzeug.utils import secure_filename
from werkzeug.exceptions import HTTPException

from src.utils.preprocess import clean_text
from src.utils.pdf_reader import extract_text_from_pdf
from src.utils.ocr import extract_text_from_image
from src.utils.csv_reader import extract_rows_from_csv
from src.models import db, User, Prediction
from src.auth import auth_bp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "ml", "model.pkl")
VEC_PATH = os.path.join(BASE_DIR, "ml", "vectorizer.pkl")
STATS_PATH = os.path.join(BASE_DIR, "ml", "model_stats.json")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
LOG_FOLDER = os.path.join(BASE_DIR, "logs")
INSTANCE_FOLDER = os.path.join(BASE_DIR, "instance")
ALLOWED_EXT = {"pdf", "jpg", "jpeg", "png", "csv"}
MAX_MB = 100
SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")

for folder in (UPLOAD_FOLDER, LOG_FOLDER, INSTANCE_FOLDER):
    os.makedirs(folder, exist_ok=True)


def setup_logging():
    log_format = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    file_handler = RotatingFileHandler(
        os.path.join(LOG_FOLDER, "app.log"),
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter(log_format, datefmt=date_format))

    error_handler = RotatingFileHandler(
        os.path.join(LOG_FOLDER, "error.log"),
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(logging.Formatter(log_format, datefmt=date_format))

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter(log_format, datefmt=date_format))

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(error_handler)
    root_logger.addHandler(console_handler)


setup_logging()
logger = logging.getLogger(__name__)

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "web", "templates"),
    static_folder=os.path.join(BASE_DIR, "web", "static"),
    static_url_path="/static",
)
app.instance_path = INSTANCE_FOLDER
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_MB * 1024 * 1024
app.config["SQLALCHEMY_DATABASE_URI"] = (
    f"sqlite:///{os.path.join(INSTANCE_FOLDER, 'app.db')}"
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["SECRET_KEY"] = SECRET_KEY

db.init_app(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "auth.login"
login_manager.login_message = "Please log in to access this page."
login_manager.login_message_category = "info"


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


with app.app_context():
    db.create_all()
    logger.info("Database initialised.")

app.register_blueprint(auth_bp)

model = None
vectorizer = None


def load_model():
    global model, vectorizer
    try:
        if os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH):
            with open(MODEL_PATH, "rb") as f:
                model = pickle.load(f)
            with open(VEC_PATH, "rb") as f:
                vectorizer = pickle.load(f)
            logger.info("Model and vectorizer loaded successfully.")
        else:
            logger.warning(
                "model.pkl or vectorizer.pkl not found. Run train_model.py first."
            )
    except Exception as exc:
        logger.error("Failed to load model: %s", exc)
        model = None
        vectorizer = None


load_model()


@app.before_request
def before_request_logging():
    g.start_time = time.time()
    logger.info(
        "Request: %s %s from %s", request.method, request.path, request.remote_addr
    )


@app.after_request
def after_request_logging(response):
    if hasattr(g, "start_time"):
        duration = round((time.time() - g.start_time) * 1000, 2)
        logger.info(
            "Response: %s %s — %d (%dms)",
            request.method,
            request.path,
            response.status_code,
            duration,
        )
    return response


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


def classify(text: str) -> dict:
    if model is None or vectorizer is None:
        raise RuntimeError(
            "Model not loaded. Please run train_model.py and restart the server."
        )

    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Extracted text is empty after preprocessing.")

    vec = vectorizer.transform([cleaned])
    label = int(model.predict(vec)[0])
    proba = model.predict_proba(vec)[0][label]

    return {
        "prediction": "Real" if label == 1 else "Fake",
        "confidence": round(float(proba), 4),
        "label": label,
    }


def save_prediction(user, text_snippet, prediction, confidence, input_type="text"):
    if user and user.is_authenticated:
        try:
            pred = Prediction(
                user_id=user.id,
                text_snippet=text_snippet[:1000],
                prediction=prediction,
                confidence=confidence,
                input_type=input_type,
            )
            db.session.add(pred)
            db.session.commit()
            logger.info("Prediction saved for user %s: %s", user.username, prediction)
        except Exception as exc:
            logger.error(
                "Failed to save prediction for user %s: %s", user.username, exc
            )
            db.session.rollback()


@app.route("/")
def index():
    if not current_user.is_authenticated:
        return redirect(url_for("auth.login"))
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if not current_user.is_authenticated:
        return jsonify({"error": "Authentication required."}), 401

    input_type = "text"

    try:
        if request.is_json:
            data = request.get_json(silent=True) or {}
            raw_text = (data.get("text") or "").strip()
            if not raw_text:
                return jsonify({"error": "No text provided."}), 400
            if len(raw_text) < 20:
                return jsonify(
                    {
                        "error": "Text is too short. Please provide at least 20 characters."
                    }
                ), 400

            result = classify(raw_text)
            result["extracted_text"] = raw_text[:500]
            save_prediction(
                current_user,
                raw_text,
                result["prediction"],
                result["confidence"],
                "text",
            )
            return jsonify(result)

        if "file" not in request.files:
            return jsonify({"error": "No file or text provided."}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No file selected."}), 400

        if not allowed_file(file.filename):
            return jsonify(
                {"error": "Invalid file type. Allowed: PDF, JPG, PNG, CSV."}
            ), 415

        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(file_path)

        try:
            ext = filename.rsplit(".", 1)[1].lower()

            if ext == "csv":
                return _handle_csv_batch(file_path)

            if ext == "pdf":
                raw_text = extract_text_from_pdf(file_path)
                input_type = "pdf"
            else:
                raw_text = extract_text_from_image(file_path)
                input_type = "image"

            result = classify(raw_text)
            result["extracted_text"] = raw_text[:500]
            save_prediction(
                current_user,
                raw_text,
                result["prediction"],
                result["confidence"],
                input_type,
            )
            return jsonify(result)

        finally:
            if os.path.exists(file_path):
                os.remove(file_path)

    except RuntimeError as exc:
        logger.error("Model error during prediction: %s", exc)
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        logger.warning("Validation error during prediction: %s", exc)
        return jsonify({"error": str(exc)}), 422
    except Exception as exc:
        logger.error(
            "Unexpected error during prediction: %s\n%s", exc, traceback.format_exc()
        )
        return jsonify(
            {"error": "An unexpected error occurred. Please try again."}
        ), 500


@app.route("/predict-csv", methods=["POST"])
def predict_csv():
    if not current_user.is_authenticated:
        return jsonify({"error": "Authentication required."}), 401

    if "file" not in request.files:
        return jsonify({"error": "No file provided."}), 400

    file = request.files["file"]
    if file.filename == "" or not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Please upload a .csv file."}), 400

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(file_path)

    try:
        return _handle_csv_batch(file_path)
    finally:
        if os.path.exists(file_path):
            os.remove(file_path)


def _handle_csv_batch(file_path: str):
    try:
        rows = extract_rows_from_csv(file_path)
    except ValueError as exc:
        logger.warning("CSV parsing error: %s", exc)
        return jsonify({"error": str(exc)}), 422

    if model is None or vectorizer is None:
        return jsonify(
            {
                "error": "Model not loaded. Please run train_model.py and restart the server."
            }
        ), 503

    results = []
    correct = 0
    has_labels = False
    fake_count = 0
    real_count = 0
    errors = 0

    for row in rows:
        try:
            res = classify(row["text"])
        except ValueError as exc:
            logger.warning("Classification error for row %d: %s", row["index"], exc)
            res = {"prediction": "Error", "confidence": 0.0, "label": -1}
            errors += 1
        except Exception as exc:
            logger.error("Unexpected error for row %d: %s", row["index"], exc)
            res = {"prediction": "Error", "confidence": 0.0, "label": -1}
            errors += 1

        if res["prediction"] == "Real":
            real_count += 1
        elif res["prediction"] == "Fake":
            fake_count += 1

        if row["label"] is not None:
            has_labels = True
            if res["label"] == row["label"]:
                correct += 1

        results.append(
            {
                "index": row["index"],
                "prediction": res["prediction"],
                "confidence": res["confidence"],
                "snippet": row["text"][:120].strip(),
            }
        )

        save_prediction(
            current_user, row["text"], res["prediction"], res["confidence"], "csv"
        )

    total = len(results)
    accuracy = round(correct / total, 4) if has_labels and total > 0 else None

    logger.info(
        "Batch CSV complete: %d rows, %d real, %d fake, %d errors",
        total,
        real_count,
        fake_count,
        errors,
    )

    return jsonify(
        {
            "total": total,
            "fake_count": fake_count,
            "real_count": real_count,
            "accuracy": accuracy,
            "errors": errors,
            "rows": results,
        }
    )


@app.route("/health")
def health():
    return jsonify(
        {
            "status": "ok",
            "model_loaded": model is not None,
            "timestamp": datetime.utcnow().isoformat(),
        }
    )


@app.route("/model-stats")
def model_stats():
    if not current_user.is_authenticated:
        return jsonify({"error": "Authentication required."}), 401

    if not os.path.exists(STATS_PATH):
        logger.warning("model_stats.json not found.")
        return jsonify(
            {"error": "model_stats.json not found. Run train_model.py first."}
        ), 404

    try:
        with open(STATS_PATH, "r") as f:
            stats = json.load(f)
        return jsonify(stats)
    except json.JSONDecodeError as exc:
        logger.error("Invalid JSON in model_stats.json: %s", exc)
        return jsonify({"error": "Corrupted model stats file."}), 500
    except Exception as exc:
        logger.error("Error reading model_stats.json: %s", exc)
        return jsonify({"error": str(exc)}), 500


@app.errorhandler(400)
def bad_request(error):
    return jsonify({"error": "Bad request. Please check your input."}), 400


@app.errorhandler(401)
def unauthorized(error):
    if request.is_json:
        return jsonify({"error": "Authentication required."}), 401
    return redirect(url_for("auth.login"))


@app.errorhandler(403)
def forbidden(error):
    return jsonify(
        {"error": "You do not have permission to access this resource."}
    ), 403


@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Resource not found."}), 404


@app.errorhandler(413)
def request_entity_too_large(error):
    return jsonify({"error": f"File too large. Maximum size is {MAX_MB}MB."}), 413


@app.errorhandler(422)
def unprocessable_entity(error):
    return jsonify(
        {"error": "Unable to process the request. Please check your input."}
    ), 422


@app.errorhandler(500)
def internal_server_error(error):
    logger.error("Internal server error: %s", error)
    return jsonify(
        {"error": "An internal server error occurred. Please try again later."}
    ), 500


@app.errorhandler(Exception)
def handle_exception(error):
    if isinstance(error, HTTPException):
        return jsonify({"error": error.description}), error.code

    logger.error("Unhandled exception: %s\n%s", error, traceback.format_exc())
    return jsonify({"error": "An unexpected error occurred. Please try again."}), 500


if __name__ == "__main__":
    logger.info("Starting News Detector on http://0.0.0.0:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)
