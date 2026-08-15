import io
import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_file,
    session,
    stream_with_context,
)
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from src.services import (
    DocumentIndexService,
    InMemoryRateLimiter,
    MedicalChatService,
    OperationTracker,
    QueryLogger,
)

load_dotenv()

QUICK_PROMPTS = [
    "Summarize the key symptoms mentioned in the uploaded documents.",
    "What urgent warning signs are described in these documents?",
    "List contraindications or cautions mentioned in the available medical content.",
    "What follow-up care is recommended in the selected documents?",
]

ROLE_LEVELS = {"viewer": 1, "editor": 2, "admin": 3}


def configure_logging(app):
    level_name = app.config.get("LOG_LEVEL", "INFO").upper()
    log_level = getattr(logging, level_name, logging.INFO)
    root_logger = logging.getLogger()

    if not root_logger.handlers:
        logging.basicConfig(
            level=log_level,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )
    else:
        root_logger.setLevel(log_level)

    app.logger.setLevel(log_level)


def parse_bool(value):
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def parse_selected_documents(value):
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass
        return [item.strip() for item in value.split(",") if item.strip()]
    return []


def build_chat_export(history):
    lines = ["# Medical Chat Export", ""]
    for turn in history:
        role = "User" if turn.get("role") == "user" else "Assistant"
        lines.append(f"## {role}")
        lines.append(turn.get("content", ""))
        lines.append("")
    return "\n".join(lines)


def parse_auth_users(app_users_json, admin_password):
    users = []
    raw = (app_users_json or "").strip()
    if raw:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            parsed = parsed.get("users", [])
        if not isinstance(parsed, list):
            raise RuntimeError("APP_USERS_JSON must be a JSON list or an object with a 'users' list.")

        for item in parsed:
            username = str(item.get("username", "")).strip()
            password = str(item.get("password", ""))
            roles = [str(role).strip().lower() for role in item.get("roles", []) if str(role).strip()]
            roles = [role for role in roles if role in ROLE_LEVELS]
            if username and password and roles:
                users.append({"username": username, "password": password, "roles": roles})

    if not users and admin_password:
        users.append({"username": "admin", "password": admin_password, "roles": ["admin"]})

    return users


def create_app(test_config=None, chat_service=None, index_service=None):
    base_dir = Path(__file__).resolve().parent
    logs_dir = base_dir / "logs"
    app = Flask(__name__)
    app.config.from_mapping(
        DATA_DIR=str(base_dir / "data"),
        CHROMA_DIR=str(base_dir / "chroma_db"),
        LOGS_DIR=str(logs_dir),
        COLLECTION_NAME=os.environ.get("COLLECTION_NAME", "medical-chatbot"),
        OLLAMA_BASE_URL=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
        OLLAMA_MODEL=os.environ.get("OLLAMA_MODEL", "llama3.2"),
        EMBEDDING_MODEL_NAME=os.environ.get(
            "EMBEDDING_MODEL_NAME",
            "sentence-transformers/all-MiniLM-L6-v2",
        ),
        LOG_LEVEL=os.environ.get("LOG_LEVEL", "INFO"),
        MAX_CONTENT_LENGTH=16 * 1024 * 1024,
        SECRET_KEY=os.environ.get("FLASK_SECRET_KEY", "local-medical-chatbot-dev-secret"),
        CHAT_HISTORY_LIMIT=int(os.environ.get("CHAT_HISTORY_LIMIT", "12")),
        RATE_LIMIT_REQUESTS=int(os.environ.get("RATE_LIMIT_REQUESTS", "15")),
        RATE_LIMIT_WINDOW_SECONDS=int(os.environ.get("RATE_LIMIT_WINDOW_SECONDS", "60")),
        ADMIN_PASSWORD=os.environ.get("ADMIN_PASSWORD", ""),
        APP_USERS_JSON=os.environ.get("APP_USERS_JSON", ""),
        DEFAULT_RESPONSE_LANGUAGE=os.environ.get("DEFAULT_RESPONSE_LANGUAGE", "auto"),
        ENABLE_OCR=parse_bool(os.environ.get("ENABLE_OCR", "false")),
        TESSERACT_CMD=os.environ.get("TESSERACT_CMD", ""),
        POPPLER_PATH=os.environ.get("POPPLER_PATH", ""),
        TESTING=False,
    )

    if test_config:
        app.config.update(test_config)

    data_dir = Path(app.config["DATA_DIR"])
    chroma_dir = Path(app.config["CHROMA_DIR"])
    logs_dir = Path(app.config["LOGS_DIR"])
    data_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(app)
    auth_users = parse_auth_users(app.config["APP_USERS_JSON"], app.config["ADMIN_PASSWORD"])

    operation_tracker = OperationTracker()
    query_logger = QueryLogger(logs_dir / "query_history.jsonl")
    rate_limiter = InMemoryRateLimiter(
        limit=app.config["RATE_LIMIT_REQUESTS"],
        window_seconds=app.config["RATE_LIMIT_WINDOW_SECONDS"],
    )

    chat_service = chat_service or MedicalChatService(
        collection_name=app.config["COLLECTION_NAME"],
        persist_directory=chroma_dir,
        model_name=app.config["OLLAMA_MODEL"],
        base_url=app.config["OLLAMA_BASE_URL"],
        embedding_model_name=app.config["EMBEDDING_MODEL_NAME"],
        query_logger=query_logger,
    )
    index_service = index_service or DocumentIndexService(
        data_dir=data_dir,
        collection_name=app.config["COLLECTION_NAME"],
        persist_directory=chroma_dir,
        embedding_model_name=app.config["EMBEDDING_MODEL_NAME"],
        operation_tracker=operation_tracker,
        enable_ocr=app.config["ENABLE_OCR"],
        tesseract_cmd=app.config["TESSERACT_CMD"] or None,
        poppler_path=app.config["POPPLER_PATH"] or None,
    )

    app.extensions["chat_service"] = chat_service
    app.extensions["index_service"] = index_service
    app.extensions["query_logger"] = query_logger
    app.extensions["rate_limiter"] = rate_limiter
    app.extensions["auth_users"] = auth_users

    if hasattr(index_service, "sync_registry_with_data_dir"):
        try:
            index_service.sync_registry_with_data_dir()
        except Exception as exc:
            app.logger.warning("Initial document library sync failed: %s", exc)

    def session_history():
        history = session.get("chat_history", [])
        return history if isinstance(history, list) else []

    def store_history(history):
        session["chat_history"] = history[-app.config["CHAT_HISTORY_LIMIT"] :]
        session.modified = True

    def append_turn(user_message, assistant_message):
        history = session_history()
        history.extend(
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": assistant_message},
            ]
        )
        store_history(history)

    def current_preferences():
        return {
            "selected_documents": session.get("selected_documents", []),
            "selected_model": session.get("selected_model", app.config["OLLAMA_MODEL"]),
            "debug_mode": session.get("debug_mode", False),
            "response_language": session.get(
                "response_language",
                app.config["DEFAULT_RESPONSE_LANGUAGE"],
            ),
        }

    def update_preferences(payload):
        selected_documents = parse_selected_documents(payload.get("selected_documents"))
        if selected_documents or "selected_documents" in payload:
            session["selected_documents"] = selected_documents

        debug_mode = payload.get("debug")
        if debug_mode is not None:
            session["debug_mode"] = parse_bool(debug_mode)

        selected_model = (payload.get("model") or "").strip()
        if selected_model:
            session["selected_model"] = selected_model

        response_language = (
            payload.get("response_language")
            or payload.get("language")
            or session.get("response_language")
            or app.config["DEFAULT_RESPONSE_LANGUAGE"]
        )
        response_language = str(response_language).strip().lower() or "auto"
        if response_language not in {"auto", "english", "hindi"}:
            response_language = "auto"
        session["response_language"] = response_language

        session.modified = True

    def admin_required():
        return bool(auth_users)

    def current_user():
        return session.get("auth_user", "")

    def current_roles():
        if not admin_required():
            return ["admin"]
        roles = session.get("auth_roles", [])
        return roles if isinstance(roles, list) else []

    def is_admin():
        return "admin" in current_roles() or not admin_required()

    def is_authenticated():
        return not admin_required() or bool(current_roles())

    def has_role(required_role):
        required_level = ROLE_LEVELS[required_role]
        current_level = max((ROLE_LEVELS.get(role, 0) for role in current_roles()), default=0)
        return current_level >= required_level

    def ensure_role(required_role):
        if not is_authenticated():
            raise PermissionError("Sign in is required for this action.")
        if not has_role(required_role):
            raise PermissionError(f"{required_role.capitalize()} access is required for this action.")

    def dashboard_payload():
        preferences = current_preferences()
        documents = index_service.list_documents() if hasattr(index_service, "list_documents") else []
        return {
            "documents": documents,
            "document_status": index_service.get_status() if hasattr(index_service, "get_status") else {},
            "query_logs": query_logger.recent(limit=15),
            "query_stats": query_logger.stats(),
            "snapshots": index_service.list_snapshots() if hasattr(index_service, "list_snapshots") else [],
            "health": {
                "app": "ok",
                "chat_service": chat_service.status(),
                "document_count": index_service.document_count(),
                "collection_name": app.config["COLLECTION_NAME"],
                "chroma_dir": str(chroma_dir),
                "ollama_base_url": app.config["OLLAMA_BASE_URL"],
                "ocr_enabled": app.config["ENABLE_OCR"],
            },
            "preferences": preferences,
            "models": chat_service.get_available_models() if hasattr(chat_service, "get_available_models") else [],
            "history": session_history(),
            "admin": {
                "required": admin_required(),
                "authenticated": is_authenticated(),
                "username": current_user() if admin_required() else "local",
                "roles": current_roles(),
                "capabilities": {
                    "viewer": has_role("viewer") if admin_required() else True,
                    "editor": has_role("editor") if admin_required() else True,
                    "admin": has_role("admin") if admin_required() else True,
                },
            },
            "quick_prompts": QUICK_PROMPTS,
        }

    def run_chat(message):
        preferences = current_preferences()
        try:
            return chat_service.ask(
                message,
                history=session_history(),
                selected_documents=preferences["selected_documents"],
                debug=preferences["debug_mode"],
                model_name=preferences["selected_model"],
                response_language=preferences["response_language"],
            )
        except TypeError:
            return chat_service.ask(message)

    def upload_documents_via_service(files, replace):
        try:
            return index_service.upload_files(files, replace=replace)
        except TypeError:
            return index_service.upload_files(files)

    def refresh_chat_service():
        if hasattr(chat_service, "refresh"):
            try:
                return chat_service.refresh()
            except TypeError:
                chat_service.refresh()
                return True
        return True

    @app.before_request
    def before_request_logging_and_limits():
        app.logger.info("Handling %s %s", request.method, request.path)
        if request.path in {"/get", "/chat/stream"}:
            client_key = request.remote_addr or "local"
            allowed, retry_after = rate_limiter.check(client_key)
            if not allowed:
                return jsonify(
                    {
                        "error": "Rate limit exceeded. Please wait a moment before sending another message.",
                        "retry_after": retry_after,
                    }
                ), 429
        return None

    @app.after_request
    def after_request_logging(response):
        app.logger.info(
            "Completed %s %s with status %s",
            request.method,
            request.path,
            response.status_code,
        )
        return response

    @app.route("/")
    def index():
        return render_template(
            "chat.html",
            document_count=index_service.document_count(),
            quick_prompts=QUICK_PROMPTS,
            admin_required=admin_required(),
        )

    @app.route("/get", methods=["POST"])
    def chat():
        payload = request.get_json(silent=True) or request.form
        message = (payload.get("msg") or payload.get("message") or "").strip()
        if not message:
            return jsonify({"error": "A message is required."}), 400

        update_preferences(payload)
        result = run_chat(message)
        append_turn(message, result["answer"])
        return jsonify(result)

    @app.route("/chat/stream", methods=["POST"])
    def chat_stream():
        payload = request.get_json(silent=True) or request.form
        message = (payload.get("msg") or payload.get("message") or "").strip()
        if not message:
            return jsonify({"error": "A message is required."}), 400

        update_preferences(payload)
        result = run_chat(message)
        append_turn(message, result["answer"])

        def generate():
            words = result["answer"].split()
            buffer = []
            for word in words:
                buffer.append(word)
                if len(buffer) >= 10:
                    yield json.dumps({"type": "chunk", "content": " ".join(buffer) + " "}) + "\n"
                    buffer = []
            if buffer:
                yield json.dumps({"type": "chunk", "content": " ".join(buffer) + " "}) + "\n"
            yield json.dumps({"type": "final", "payload": result}) + "\n"

        return Response(stream_with_context(generate()), mimetype="application/x-ndjson")

    @app.route("/chat/history", methods=["GET"])
    def chat_history():
        return jsonify(
            {
                "history": session_history(),
                "preferences": current_preferences(),
            }
        )

    @app.route("/chat/history/reset", methods=["POST"])
    def reset_chat_history():
        session["chat_history"] = []
        session.modified = True
        return jsonify({"message": "Chat history cleared."})

    @app.route("/chat/export", methods=["GET"])
    def export_chat():
        export_text = build_chat_export(session_history())
        buffer = io.BytesIO(export_text.encode("utf-8"))
        buffer.seek(0)
        return send_file(
            buffer,
            as_attachment=True,
            download_name="medical-chat-export.md",
            mimetype="text/markdown",
        )

    @app.route("/chat/preferences", methods=["POST"])
    def set_preferences():
        payload = request.get_json(silent=True) or request.form
        update_preferences(payload)
        return jsonify({"preferences": current_preferences()})

    @app.route("/documents", methods=["GET"])
    def list_documents():
        search = (request.args.get("q") or "").strip()
        return jsonify({"documents": index_service.list_documents(search=search)})

    @app.route("/documents/upload", methods=["POST"])
    def upload_documents():
        ensure_role("editor")
        files = request.files.getlist("documents")
        replace = parse_bool(request.form.get("replace"))
        saved_files = upload_documents_via_service(files, replace=replace)
        should_reindex = parse_bool(request.form.get("reindex"))

        response_payload = {
            "message": "Documents uploaded successfully.",
            "uploaded_files": saved_files,
            "document_count": index_service.document_count(),
            "documents": index_service.list_documents() if hasattr(index_service, "list_documents") else [],
        }
        status_code = 201

        if should_reindex:
            reindex_result = index_service.rebuild_index()
            refresh_chat_service()
            response_payload.update(
                {
                    "message": "Documents uploaded and local index rebuilt successfully.",
                    "reindex": reindex_result,
                    "chat_service": chat_service.status(),
                }
            )
            status_code = 200

        return jsonify(response_payload), status_code

    @app.route("/documents/sync", methods=["POST"])
    def sync_documents():
        ensure_role("editor")
        if not hasattr(index_service, "sync_registry_with_data_dir"):
            raise RuntimeError("Document sync is not available for this index service.")

        sync_result = index_service.sync_registry_with_data_dir()
        response_payload = {
            "message": "Document library synced successfully.",
            "sync": sync_result,
            "documents": index_service.list_documents() if hasattr(index_service, "list_documents") else [],
        }
        if parse_bool((request.get_json(silent=True) or request.form).get("reindex")):
            reindex_result = index_service.rebuild_index()
            refresh_chat_service()
            response_payload["reindex"] = reindex_result
            response_payload["chat_service"] = chat_service.status()
        return jsonify(response_payload)

    @app.route("/documents/<path:filename>", methods=["DELETE"])
    def delete_document(filename):
        ensure_role("admin")
        result = index_service.delete_document(filename)
        if parse_bool(request.args.get("reindex")):
            reindex_result = index_service.rebuild_index()
            result["reindex"] = reindex_result
            refresh_chat_service()
            result["chat_service"] = chat_service.status()
        return jsonify(result)

    @app.route("/documents/reindex", methods=["POST"])
    def reindex_documents():
        ensure_role("editor")
        reindex_result = index_service.rebuild_index()
        refresh_chat_service()
        return jsonify(
            {
                "message": "Local document index rebuilt successfully.",
                "reindex": reindex_result,
                "chat_service": chat_service.status(),
            }
        )

    @app.route("/documents/status", methods=["GET"])
    def documents_status():
        return jsonify(index_service.get_status())

    @app.route("/documents/snapshots", methods=["GET", "POST"])
    def snapshots():
        ensure_role("admin")
        if request.method == "POST":
            payload = request.get_json(silent=True) or request.form
            snapshot = index_service.create_snapshot(label=(payload.get("label") or "").strip() or None)
            return jsonify({"message": "Snapshot created successfully.", "snapshot": snapshot}), 201
        return jsonify({"snapshots": index_service.list_snapshots()})

    @app.route("/documents/snapshots/<snapshot_id>/restore", methods=["POST"])
    def restore_snapshot(snapshot_id):
        ensure_role("admin")
        result = index_service.restore_snapshot(snapshot_id)
        refresh_chat_service()
        return jsonify({"message": f"Snapshot '{snapshot_id}' restored successfully.", "snapshot": result})

    @app.route("/admin/dashboard", methods=["GET"])
    def admin_dashboard():
        if admin_required() and not is_authenticated():
            return jsonify(
                {
                    "admin": {"required": True, "authenticated": False, "roles": [], "capabilities": {}},
                    "quick_prompts": QUICK_PROMPTS,
                }
            ), 401
        return jsonify(dashboard_payload())

    @app.route("/admin/models", methods=["GET"])
    def admin_models():
        if admin_required():
            ensure_role("viewer")
        return jsonify({"models": chat_service.get_available_models()})

    @app.route("/admin/query-logs", methods=["GET"])
    def admin_query_logs():
        ensure_role("viewer")
        return jsonify({"query_logs": query_logger.recent(limit=25), "stats": query_logger.stats()})

    @app.route("/admin/login", methods=["POST"])
    def admin_login():
        if not admin_required():
            session["auth_user"] = "local"
            session["auth_roles"] = ["admin"]
            return jsonify({"message": "Admin mode is open in this environment."})

        payload = request.get_json(silent=True) or request.form
        username = (payload.get("username") or "").strip()
        password = payload.get("password", "")
        if not username and len(auth_users) == 1 and auth_users[0]["username"] == "admin":
            username = "admin"

        matching_user = next(
            (
                user
                for user in auth_users
                if user["username"] == username and user["password"] == password
            ),
            None,
        )
        if not matching_user:
            return jsonify({"error": "Invalid username or password."}), 401

        session["auth_user"] = matching_user["username"]
        session["auth_roles"] = matching_user["roles"]
        session.modified = True
        return jsonify(
            {
                "message": f"Signed in as {matching_user['username']}.",
                "roles": matching_user["roles"],
            }
        )

    @app.route("/admin/logout", methods=["POST"])
    def admin_logout():
        session["auth_user"] = ""
        session["auth_roles"] = []
        session.modified = True
        return jsonify({"message": "Admin session cleared."})

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify(
            {
                "status": "ok",
                "config": {
                    "document_count": index_service.document_count(),
                    "data_dir": str(data_dir),
                    "chroma_dir": str(chroma_dir),
                    "collection_name": app.config["COLLECTION_NAME"],
                    "ollama_base_url": app.config["OLLAMA_BASE_URL"],
                    "ollama_model": app.config["OLLAMA_MODEL"],
                    "embedding_model_name": app.config["EMBEDDING_MODEL_NAME"],
                    "ocr_enabled": app.config["ENABLE_OCR"],
                    "admin_required": admin_required(),
                    "default_response_language": app.config["DEFAULT_RESPONSE_LANGUAGE"],
                },
                "chat_service": chat_service.status(),
                "document_status": index_service.get_status() if hasattr(index_service, "get_status") else {},
                "query_stats": query_logger.stats(),
            }
        )

    @app.route("/health/ready", methods=["GET"])
    def readiness():
        chat_status = chat_service.status(check_ready=True)
        document_status = index_service.get_status() if hasattr(index_service, "get_status") else {}
        is_ready = chat_status.get("ready") and document_status.get("document_count", 0) >= 1
        return (
            jsonify(
                {
                    "status": "ready" if is_ready else "not_ready",
                    "chat_service": chat_status,
                    "document_status": document_status,
                }
            ),
            200 if is_ready else 503,
        )

    @app.errorhandler(RequestEntityTooLarge)
    def handle_large_file(_error):
        return jsonify({"error": "Uploaded file is too large. Maximum size is 16 MB."}), 413

    @app.errorhandler(PermissionError)
    def handle_permission_error(error):
        return jsonify({"error": str(error)}), 403

    @app.errorhandler(ValueError)
    def handle_value_error(error):
        app.logger.warning("Validation error: %s", error)
        return jsonify({"error": str(error)}), 400

    @app.errorhandler(RuntimeError)
    def handle_runtime_error(error):
        app.logger.warning("Runtime error: %s", error)
        return jsonify({"error": str(error)}), 503

    @app.errorhandler(Exception)
    def handle_exception(error):
        if isinstance(error, HTTPException):
            return jsonify({"error": error.description}), error.code

        app.logger.exception("Unhandled application error.")
        return jsonify({"error": "Internal server error."}), 500

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
