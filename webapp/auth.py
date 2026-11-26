"""Authentication at the Flask boundary, leaving station handlers unchanged."""

from __future__ import annotations

import hmac
import os
import re
import sqlite3
import time
from pathlib import Path

from flask import Blueprint, g, jsonify, redirect, render_template, request, url_for

from webapp.auth_store import (
    AuthStore,
    DEFAULT_AUTH_DB_PATH,
    LoginThrottled,
    SESSION_SECONDS,
)

auth_bp = Blueprint("auth", __name__)
COOKIE_NAME = "powder_session"
_INGEST_ENDPOINTS = frozenset({"ingest_frame", "ingest_event", "ingest_end"})
_MACHINE_ENDPOINTS = _INGEST_ENDPOINTS | {"start_station"}
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
_MESSAGES = {
    "created": "Account created.",
    "updated": "Account access updated.",
    "reset": "Password reset. That user's existing logins have been revoked.",
}


def _store() -> AuthStore:
    from flask import current_app

    return current_app.extensions["powder_auth_store"]


def _csrf_valid() -> bool:
    session = g.auth_session
    supplied = request.headers.get("X-CSRF-Token") or request.form.get("csrf_token", "")
    return bool(
        session
        and supplied
        and hmac.compare_digest(
            supplied.encode("utf-8"), session["csrf_token"].encode("utf-8")
        )
    )


def _error(message: str, status: int):
    if request.path.startswith("/api/"):
        return jsonify(error=message, login_url=url_for("auth.login")), status
    return render_template("auth/error.html", error=message), status


def _next_url() -> str:
    # Only human-facing destinations; never reflect an external URL into Location.
    value = request.form.get("next") or request.args.get("next")
    return "/auth/users" if value == "/auth/users" else "/"


def _require_admin():
    if not g.auth_user or not g.auth_user["is_admin"]:
        return _error("Only administrators can manage accounts.", 403)
    return None


def _users_page(error: str | None = None, status: int = 200):
    return render_template(
        "auth/users.html",
        users=_store().list_users(),
        error=error,
        message=_MESSAGES.get(request.args.get("message")),
    ), status


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    error = None
    status = 200
    username = ""
    if request.method == "POST":
        if not _csrf_valid():
            return _error(
                "This form has expired. Reload the sign-in page and try again.", 403
            )
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        try:
            user = _store().authenticate(
                username, password, request.remote_addr or "unknown"
            )
        except LoginThrottled as exc:
            error, status = str(exc), 429
        else:
            if user is not None:
                old_token = request.cookies.get(COOKIE_NAME, "")
                token, session = _store().create_session(user["id"])
                _store().delete_session(old_token)
                g.auth_new_cookie = token
                g.auth_session = session
                return redirect(_next_url(), code=303)
            error, status = "Invalid username or password.", 401
    elif g.auth_session is None:
        token, session = _store().create_session()
        g.auth_session = session
        g.auth_new_cookie = token
    return render_template(
        "auth/login.html", error=error, username=username, next_url=_next_url()
    ), status


@auth_bp.post("/logout")
def logout():
    _store().delete_session(request.cookies.get(COOKIE_NAME, ""))
    response = redirect(url_for("auth.login"), code=303)
    response.delete_cookie(COOKIE_NAME, path="/", httponly=True, samesite="Strict")
    return response


@auth_bp.get("/users")
def users():
    if (error := _require_admin()) is not None:
        return error
    return _users_page()


@auth_bp.post("/users")
def create_user():
    if (error := _require_admin()) is not None:
        return error
    try:
        _store().create_user(
            request.form.get("username", ""),
            request.form.get("password", ""),
            is_admin=request.form.get("is_admin") == "1",
        )
    except ValueError as exc:
        return _users_page(str(exc), 400)
    return redirect(url_for("auth.users", message="created"), code=303)


@auth_bp.post("/users/<int:user_id>/enabled")
def set_enabled(user_id):
    if (error := _require_admin()) is not None:
        return error
    enabled = request.form.get("enabled")
    if enabled not in ("0", "1"):
        return _users_page(
            "Choose whether the account should be active or disabled.", 400
        )
    try:
        _store().set_enabled(user_id, enabled == "1")
    except ValueError as exc:
        return _users_page(str(exc), 400)
    return redirect(url_for("auth.users", message="updated"), code=303)


@auth_bp.post("/users/<int:user_id>/password")
def reset_password(user_id):
    if (error := _require_admin()) is not None:
        return error
    try:
        _store().reset_password(user_id, request.form.get("password", ""))
    except ValueError as exc:
        return _users_page(str(exc), 400)
    return redirect(url_for("auth.users", message="reset"), code=303)


@auth_bp.errorhandler(sqlite3.Error)
def auth_database_error(exc):
    from flask import current_app

    current_app.logger.error(
        "Authentication database unavailable: %s", type(exc).__name__
    )
    return _error("Account service is unavailable. Please try again.", 503)


def init_auth(app) -> None:
    """Install default-deny authentication and CSRF checks for this webapp."""
    app.config.setdefault(
        "POWDER_AUTH_STATION_TOKEN", os.environ.get("POWDER_AUTH_STATION_TOKEN", "")
    )
    app.config.setdefault(
        "POWDER_AUTH_COOKIE_SECURE", os.environ.get("POWDER_AUTH_COOKIE_SECURE") == "1"
    )
    app.extensions["powder_auth_store"] = AuthStore(
        Path(os.environ.get("POWDER_AUTH_DB", str(DEFAULT_AUTH_DB_PATH)))
    )
    app.register_blueprint(auth_bp, url_prefix="/auth")

    @app.before_request
    def authenticate_request():
        g.auth_session = None
        g.auth_user = None
        if request.endpoint == "static":
            return None
        # These are small authentication forms; retain existing upload limits elsewhere.
        if request.path.startswith("/auth/"):
            request.max_content_length = 8 * 1024
        authorization = request.headers.get("Authorization", "")
        if request.endpoint in _INGEST_ENDPOINTS or authorization:
            if request.endpoint not in _MACHINE_ENDPOINTS or request.method != "POST":
                return _error("Station credentials cannot access this endpoint.", 403)
            configured = app.config["POWDER_AUTH_STATION_TOKEN"]
            supplied = (
                authorization.removeprefix("Bearer ")
                if authorization.startswith("Bearer ")
                else ""
            )
            if not re.fullmatch(
                r"[A-Za-z0-9_-]{32,256}", configured
            ) or not hmac.compare_digest(
                supplied.encode("utf-8"), configured.encode("utf-8")
            ):
                return _error("Valid station credentials are required.", 401)
            return None
        token = request.cookies.get(COOKIE_NAME, "")
        try:
            g.auth_session = (
                _store().get_session(token) if token and len(token) <= 128 else None
            )
        except sqlite3.Error as exc:
            return auth_database_error(exc)
        if g.auth_session and g.auth_session["user_id"] is not None:
            g.auth_user = {
                "id": g.auth_session["user_id"],
                "username": g.auth_session["username"],
                "is_admin": g.auth_session["is_admin"],
            }
        if request.endpoint == "auth.login":
            return None
        if g.auth_user is None:
            if request.path.startswith("/api/"):
                return _error("Please sign in to access the application.", 401)
            return redirect(
                url_for(
                    "auth.login",
                    next="/auth/users" if request.path == "/auth/users" else "/",
                )
            )
        if request.method not in _SAFE_METHODS and not _csrf_valid():
            return _error("This form has expired. Reload the page and try again.", 403)
        return None

    @app.context_processor
    def auth_context():
        session = getattr(g, "auth_session", None)
        return {
            "auth_user": getattr(g, "auth_user", None),
            "auth_csrf_token": session["csrf_token"] if session else "",
            "auth_expires_at": session["expires_at"] if session else 0,
        }

    @app.after_request
    def authentication_response(response):
        if request.endpoint == "static":
            return response
        response.headers["Cache-Control"] = "no-store"
        response.vary.add("Cookie")
        if token := getattr(g, "auth_new_cookie", None):
            session = g.auth_session
            response.set_cookie(
                COOKIE_NAME,
                token,
                max_age=SESSION_SECONDS if session["user_id"] else 900,
                httponly=True,
                secure=app.config["POWDER_AUTH_COOKIE_SECURE"],
                samesite="Strict",
                path="/",
            )
        # Streaming responses outlive the request. Recheck sessions so revoked or
        # expired users cannot keep receiving camera images through an open stream.
        if response.is_streamed and getattr(g, "auth_user", None):
            original = response.response
            token = request.cookies.get(COOKIE_NAME, "")
            store = _store()

            def authenticated_stream():
                checked_at = 0.0
                try:
                    for chunk in original:
                        now = time.monotonic()
                        if now - checked_at >= 1.0:
                            try:
                                session = store.get_session(token)
                            except sqlite3.Error:
                                break
                            if not session or session["user_id"] is None:
                                break
                            checked_at = now
                        yield chunk
                finally:
                    close = getattr(original, "close", None)
                    if close:
                        close()

            response.response = authenticated_stream()
        return response
