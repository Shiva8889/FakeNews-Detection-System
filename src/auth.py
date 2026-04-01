import logging
from datetime import datetime

from flask import Blueprint, render_template, request, redirect, url_for, flash, jsonify
from flask_login import login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash

from src.models import db, User, Prediction

auth_bp = Blueprint("auth", __name__, url_prefix="/auth")
logger = logging.getLogger(__name__)


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("index"))

    if request.method == "POST":
        is_api = request.is_json

        if is_api:
            data = request.get_json(silent=True) or {}
            username = (data.get("username") or "").strip()
            email = (data.get("email") or "").strip()
            password = data.get("password") or ""
        else:
            username = (request.form.get("username") or "").strip()
            email = (request.form.get("email") or "").strip()
            password = request.form.get("password") or ""

        errors = []

        if not username or len(username) < 3:
            errors.append("Username must be at least 3 characters.")
        if len(username) > 80:
            errors.append("Username is too long (max 80 characters).")
        if not email or "@" not in email:
            errors.append("Please enter a valid email address.")
        if len(email) > 120:
            errors.append("Email is too long (max 120 characters).")
        if not password or len(password) < 6:
            errors.append("Password must be at least 6 characters.")
        if len(password) > 128:
            errors.append("Password is too long (max 128 characters).")

        if User.query.filter_by(username=username).first():
            errors.append("Username already taken.")
        if User.query.filter_by(email=email).first():
            errors.append("Email already registered.")

        if errors:
            if is_api:
                return jsonify({"errors": errors}), 400
            for error in errors:
                flash(error, "error")
            return render_template("auth/register.html"), 400

        user = User(
            username=username,
            email=email,
            password_hash=generate_password_hash(password, method="pbkdf2:sha256"),
        )
        db.session.add(user)
        db.session.commit()

        logger.info("New user registered: %s", username)

        if is_api:
            return jsonify({"message": "Registration successful. Please log in."}), 201

        flash("Registration successful! Please log in.", "success")
        return redirect(url_for("auth.login"))

    return render_template("auth/register.html")


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("index"))

    if request.method == "POST":
        is_api = request.is_json

        if is_api:
            data = request.get_json(silent=True) or {}
            username = (data.get("username") or "").strip()
            password = data.get("password") or ""
        else:
            username = (request.form.get("username") or "").strip()
            password = request.form.get("password") or ""

        if not username or not password:
            if is_api:
                return jsonify({"error": "Username and password are required."}), 400
            flash("Please enter both username and password.", "error")
            return render_template("auth/login.html"), 400

        user = User.query.filter_by(username=username).first()

        if user and check_password_hash(user.password_hash, password):
            if not user.is_active:
                if is_api:
                    return jsonify(
                        {"error": "Account is deactivated. Contact support."}
                    ), 403
                flash("Your account has been deactivated. Contact support.", "error")
                return render_template("auth/login.html"), 403

            login_user(user)
            user.last_login = datetime.utcnow()
            db.session.commit()

            logger.info("User logged in: %s", username)

            if is_api:
                return jsonify(
                    {
                        "message": "Login successful.",
                        "user": {
                            "id": user.id,
                            "username": user.username,
                            "email": user.email,
                        },
                    }
                )

            flash(f"Welcome back, {user.username}!", "success")
            next_page = request.args.get("next")
            return redirect(next_page or url_for("index"))

        logger.warning("Failed login attempt for: %s", username)

        if is_api:
            return jsonify({"error": "Invalid username or password."}), 401

        flash("Invalid username or password.", "error")
        return render_template("auth/login.html"), 401

    return render_template("auth/login.html")


@auth_bp.route("/logout", methods=["GET", "POST"])
@login_required
def logout():
    username = current_user.username
    logout_user()
    logger.info("User logged out: %s", username)
    flash("You have been logged out.", "info")
    return redirect(url_for("auth.login"))


@auth_bp.route("/profile")
@login_required
def profile():
    page = request.args.get("page", 1, type=int)
    per_page = 20
    predictions = current_user.predictions.order_by(
        Prediction.created_at.desc()
    ).paginate(page=page, per_page=per_page, error_out=False)

    return render_template("auth/profile.html", predictions=predictions)


@auth_bp.route("/profile/delete-account", methods=["POST"])
@login_required
def delete_account():
    user_id = current_user.id
    username = current_user.username

    db.session.delete(current_user)
    db.session.commit()

    logger.warning("Account deleted: %s (ID: %d)", username, user_id)
    flash("Your account has been deleted.", "info")
    return redirect(url_for("auth.register"))


@auth_bp.route("/api/me")
@login_required
def api_me():
    return jsonify(
        {
            "id": current_user.id,
            "username": current_user.username,
            "email": current_user.email,
            "created_at": current_user.created_at.isoformat(),
            "last_login": current_user.last_login.isoformat()
            if current_user.last_login
            else None,
            "prediction_count": current_user.predictions.count(),
        }
    )
