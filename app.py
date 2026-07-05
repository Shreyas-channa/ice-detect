"""
SAR Iceberg Detector — Flask Web App.

Mirrors the flow of streamlit_app.py:
  - Pick a model (CNN / VGG16 / ResNet50)
  - Upload a SAR image
  - Run inference (sigmoid -> probability)
  - Show prediction + probability + visualizations

Endpoints:
  GET  /                 -> redirect to /dashboard or /login
  GET  /login            -> login page
  POST /login            -> authenticate (admin / 1234)
  GET  /logout           -> logout
  GET  /dashboard        -> stats + charts
  GET  /scan             -> upload form
  POST /scan             -> run inference, store, redirect to /result/<id>
  GET  /result/<id>      -> show result page for one prediction
  GET  /history          -> list of past predictions
  GET  /api/stats        -> JSON stats for dashboard charts
"""

import os
import time
import sqlite3
import secrets
from datetime import datetime
from pathlib import Path

from flask import (
    Flask, render_template, request, redirect, url_for, session,
    abort, jsonify, send_from_directory
)
from werkzeug.utils import secure_filename
from PIL import Image

# Optional: torch is heavy; we import lazily so the app boots even if
# torch is missing on the dev machine.
try:
    import torch
    from torchvision import transforms
    from models import build_model
    TORCH_AVAILABLE = True
except Exception as _e:
    TORCH_AVAILABLE = False
    _TORCH_IMPORT_ERROR = str(_e)


# ──────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────
APP_DIR = Path(__file__).parent.resolve()
UPLOAD_DIR = APP_DIR / "static" / "uploads"
DB_PATH = APP_DIR / "predictions.db"
CKPT_DIR = APP_DIR / "checkpoints"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTS = {"png", "jpg", "jpeg"}
MAX_CONTENT_MB = 10  # 10 MB hard cap

MODEL_CONFIG = {
    "cnn":      {"label": "CNN",      "ckpt": "checkpoints/cnn_best.pt",
                 "desc": "Custom 4-block CNN — recommended for SAR.",
                 "metrics": {"acc": 0.867, "f1": 0.860}},
    "vgg16":    {"label": "VGG16",    "ckpt": "checkpoints/vgg16_best.pt",
                 "desc": "ImageNet pretrained VGG16 backbone.",
                 "metrics": {"acc": 0.734, "f1": 0.733}},
    "resnet50": {"label": "ResNet50", "ckpt": "checkpoints/resnet50_best.pt",
                 "desc": "ImageNet pretrained ResNet50 backbone.",
                 "metrics": {"acc": 0.647, "f1": 0.664}},
}

DEMO_USER = "admin"
DEMO_PASS = "1234"

# ──────────────────────────────────────────────────────────
# Flask app
# ──────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET", secrets.token_hex(16))
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_MB * 1024 * 1024


# ──────────────────────────────────────────────────────────
# Database helpers
# ──────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                filename     TEXT NOT NULL,
                filepath     TEXT NOT NULL,
                file_size    INTEGER NOT NULL,
                width        INTEGER,
                height       INTEGER,
                model        TEXT NOT NULL,
                threshold    REAL NOT NULL,
                prob_iceberg REAL NOT NULL,
                result       TEXT NOT NULL,
                confidence   REAL NOT NULL,
                inference_ms REAL,
                created_at   TEXT NOT NULL
            )
        """)
        conn.commit()


init_db()


# ──────────────────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────────────────
_MODEL_CACHE = {}  # model_key -> (model, transform)


def _load_model(model_key: str):
    """Load checkpoint once and cache."""
    if not TORCH_AVAILABLE:
        raise RuntimeError(
            f"PyTorch is not installed: {_TORCH_IMPORT_ERROR}. "
            f"Install requirements.txt to enable inference."
        )

    if model_key in _MODEL_CACHE:
        return _MODEL_CACHE[model_key]

    cfg = MODEL_CONFIG[model_key]
    ckpt_path = APP_DIR / cfg["ckpt"]
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. "
            f"Train the {cfg['label']} model first (see README)."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg_dict = ckpt.get("config", {})

    model = build_model(cfg_dict.get("model_name", model_key))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    img_size = int(cfg_dict.get("img_size", 75))
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    _MODEL_CACHE[model_key] = (model, transform, device)
    return _MODEL_CACHE[model_key]


def run_inference(model_key: str, pil_image: Image.Image):
    """Returns (prob_iceberg in [0,1], inference_ms)."""
    model, transform, device = _load_model(model_key)

    x = transform(pil_image.convert("RGB")).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(x)
        prob = torch.sigmoid(logits).item()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return float(prob), float(elapsed_ms)


# ──────────────────────────────────────────────────────────
# Auth helpers
# ──────────────────────────────────────────────────────────
def login_required(view):
    from functools import wraps
    @wraps(view)
    def wrapped(*a, **kw):
        if not session.get("user"):
            return redirect(url_for("login"))
        return view(*a, **kw)
    return wrapped


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTS


# ──────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────
@app.route("/")
def index():
    if session.get("user"):
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        if username == DEMO_USER and password == DEMO_PASS:
            session["user"] = username
            return redirect(url_for("dashboard"))
        return render_template("login.html",
                               error="Invalid credentials. Try admin / 1234."), 401
    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT result, model, confidence, created_at "
            "FROM predictions ORDER BY id DESC"
        ).fetchall()
        recent = conn.execute(
            "SELECT id, filename, filepath, result, confidence, model, created_at "
            "FROM predictions ORDER BY id DESC LIMIT 5"
        ).fetchall()

    total = len(rows)
    icebergs = sum(1 for r in rows if r["result"] == "Iceberg")
    ships = total - icebergs

    avg_conf = (sum(r["confidence"] for r in rows) / total) if total else 0.0

    # Model usage breakdown for chart
    model_counts = {"cnn": 0, "vgg16": 0, "resnet50": 0}
    for r in rows:
        m = r["model"]
        if m in model_counts:
            model_counts[m] += 1

    return render_template(
        "dashboard.html",
        total=total,
        icebergs=icebergs,
        ships=ships,
        avg_conf=round(avg_conf, 1),
        recent=recent,
        model_counts=model_counts,
        model_metrics={k: v["metrics"] for k, v in MODEL_CONFIG.items()},
    )


@app.route("/scan", methods=["GET", "POST"])
@login_required
def scan():
    if request.method == "POST":
        # Validate model
        model_key = request.form.get("model", "cnn").lower()
        if model_key not in MODEL_CONFIG:
            return render_template("scan.html",
                                   models=MODEL_CONFIG,
                                   error="Unknown model selected."), 400

        # Validate threshold
        try:
            threshold = float(request.form.get("threshold", 0.5))
            threshold = max(0.0, min(1.0, threshold))
        except ValueError:
            threshold = 0.5

        # Validate file
        f = request.files.get("image")
        if not f or f.filename == "":
            return render_template("scan.html",
                                   models=MODEL_CONFIG,
                                   error="Please select an image to upload."), 400
        if not allowed_file(f.filename):
            return render_template("scan.html",
                                   models=MODEL_CONFIG,
                                   error="Only PNG / JPG / JPEG are supported."), 400

        # Save with unique name
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = secure_filename(f.filename)
        unique_name = f"{ts}_{secrets.token_hex(4)}_{safe_name}"
        save_path = UPLOAD_DIR / unique_name
        f.save(save_path)
        file_size = save_path.stat().st_size

        # Open and validate image
        try:
            pil_img = Image.open(save_path).convert("RGB")
            width, height = pil_img.size
        except Exception:
            save_path.unlink(missing_ok=True)
            return render_template("scan.html",
                                   models=MODEL_CONFIG,
                                   error="Could not read the uploaded image."), 400

        # Run inference
        try:
            prob, infer_ms = run_inference(model_key, pil_img)
        except FileNotFoundError as e:
            return render_template("scan.html",
                                   models=MODEL_CONFIG,
                                   error=str(e)), 500
        except Exception as e:
            return render_template("scan.html",
                                   models=MODEL_CONFIG,
                                   error=f"Inference failed: {e}"), 500

        # Decide label
        label = "Iceberg" if prob >= threshold else "Ship"
        confidence = round((prob if label == "Iceberg" else 1 - prob) * 100, 1)
        prob_iceberg_pct = round(prob * 100, 2)

        # Store
        rel_path = f"static/uploads/{unique_name}"
        with get_db() as conn:
            cur = conn.execute(
                """INSERT INTO predictions
                   (filename, filepath, file_size, width, height,
                    model, threshold, prob_iceberg, result, confidence,
                    inference_ms, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (safe_name, rel_path, file_size, width, height,
                 model_key, threshold, prob_iceberg_pct, label, confidence,
                 round(infer_ms, 2),
                 datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            )
            new_id = cur.lastrowid
            conn.commit()

        return redirect(url_for("result", pred_id=new_id))

    return render_template("scan.html", models=MODEL_CONFIG)


@app.route("/result/<int:pred_id>")
@login_required
def result(pred_id):
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM predictions WHERE id = ?", (pred_id,)
        ).fetchone()
    if not row:
        abort(404)

    pred = dict(row)
    pred["model_label"] = MODEL_CONFIG.get(pred["model"], {}).get("label", pred["model"])
    pred["prob_ship"] = round(100.0 - pred["prob_iceberg"], 2)
    return render_template("result.html", p=pred)


@app.route("/history")
@login_required
def history():
    q = request.args.get("q", "").strip()
    filt = request.args.get("filter", "all")

    sql = "SELECT * FROM predictions"
    args = []
    where = []
    if q:
        where.append("(filename LIKE ? OR result LIKE ?)")
        args += [f"%{q}%", f"%{q}%"]
    if filt in ("Iceberg", "Ship"):
        where.append("result = ?")
        args.append(filt)
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY id DESC"

    with get_db() as conn:
        rows = [dict(r) for r in conn.execute(sql, args).fetchall()]

    # Friendly model labels
    for r in rows:
        r["model_label"] = MODEL_CONFIG.get(r["model"], {}).get("label", r["model"])

    return render_template("history.html", predictions=rows, q=q, filt=filt)


@app.route("/api/stats")
@login_required
def api_stats():
    """JSON for dashboard charts."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT result, model, confidence, created_at FROM predictions"
        ).fetchall()

    by_day = {}
    for r in rows:
        day = (r["created_at"] or "")[:10]
        if not day:
            continue
        by_day.setdefault(day, {"Iceberg": 0, "Ship": 0})
        by_day[day][r["result"]] = by_day[day].get(r["result"], 0) + 1

    days = sorted(by_day.keys())[-14:]  # last 14 days
    return jsonify({
        "days": days,
        "iceberg_per_day": [by_day[d]["Iceberg"] for d in days],
        "ship_per_day":    [by_day[d]["Ship"]    for d in days],
        "totals": {
            "Iceberg": sum(1 for r in rows if r["result"] == "Iceberg"),
            "Ship":    sum(1 for r in rows if r["result"] == "Ship"),
        },
        "model_metrics": {k: v["metrics"] for k, v in MODEL_CONFIG.items()},
    })


# Static uploads (also handled by Flask's default static, but expose /static/uploads/<file>)
@app.route("/static/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.errorhandler(413)
def too_large(_):
    return render_template("scan.html",
                           models=MODEL_CONFIG,
                           error=f"File too large. Max {MAX_CONTENT_MB} MB."), 413


@app.errorhandler(404)
def not_found(_):
    return render_template("404.html"), 404


# ──────────────────────────────────────────────────────────
# Entry
# ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print(" SAR Iceberg Detector — Flask")
    print(f" Open: http://127.0.0.1:5000  (login: {DEMO_USER} / {DEMO_PASS})")
    print(f" Torch: {'available' if TORCH_AVAILABLE else 'NOT installed'}")
    print("=" * 60)
    app.run(debug=True, host="0.0.0.0", port=5000)
