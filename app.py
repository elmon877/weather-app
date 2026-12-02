"""
Web klasifikasi cuaca + deteksi objek (YOLO), deteksi wajah (dlib), dan chat lokal (Ollama).

Jalankan:  python app.py
Buka:      http://127.0.0.1:5000
"""
import io
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".ultralytics"))

import numpy as np
import requests
import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

import db

try:
    import dlib
except Exception:
    dlib = None

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

MODEL_PATH = BASE_DIR / "model.pth"
YOLO_MODEL_PATH = Path(os.environ.get("YOLO_MODEL", str(BASE_DIR / "yolov8n.pt")))
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "").strip()
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # maks 10 MB


def load_model():
    if not MODEL_PATH.exists():
        return None, None, None
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    classes = ckpt["classes"]
    size = ckpt.get("img_size", 224)
    net = models.mobilenet_v2(weights=None)
    net.classifier[1] = nn.Linear(net.last_channel, len(classes))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return net, classes, tf


def load_yolo():
    if YOLO is None:
        return None
    try:
        return YOLO(str(YOLO_MODEL_PATH))
    except Exception:
        return None


def load_dlib():
    if dlib is None:
        return None
    try:
        return dlib.get_frontal_face_detector()
    except Exception:
        return None


model, classes, preprocess = load_model()
yolo_model = load_yolo()
face_detector = load_dlib()
db_ready, db_error = db.init_db()


def detect_objects(img: Image.Image) -> list[dict]:
    if yolo_model is None:
        return []
    results = yolo_model(img, verbose=False, conf=0.15, iou=0.45)
    objects = []
    for r in results:
        if r.boxes is None:
            continue
        names = r.names or {}
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = [round(float(v), 1) for v in box.xyxy[0].tolist()]
            objects.append({
                "label": names.get(cls_id, str(cls_id)),
                "confidence": round(conf, 4),
                "box": [x1, y1, x2, y2],
            })
    objects.sort(key=lambda o: o["confidence"], reverse=True)
    return objects


def detect_faces(img: Image.Image) -> list[dict]:
    if face_detector is None:
        return []
    w, h = img.size
    max_dim = max(w, h)
    scale = 1.0
    if max_dim > 1000:
        scale = 1000.0 / max_dim
        resized = img.resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)
    else:
        resized = img

    arr = np.array(resized)
    upsample = 1 if max(resized.size) <= 800 else 0
    rects = face_detector(arr, upsample)
    faces = []
    for rect in rects:
        x1 = max(0.0, round(rect.left() / scale, 1))
        y1 = max(0.0, round(rect.top() / scale, 1))
        x2 = min(float(w), round(rect.right() / scale, 1))
        y2 = min(float(h), round(rect.bottom() / scale, 1))
        faces.append({"box": [x1, y1, x2, y2]})
    return faces


def get_ollama_models() -> list[str]:
    resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=2.5)
    resp.raise_for_status()
    data = resp.json()
    return [m["name"] for m in data.get("models", []) if m.get("name")]


def resolve_ollama_model() -> str | None:
    if OLLAMA_MODEL:
        return OLLAMA_MODEL
    models_list = get_ollama_models()
    return models_list[0] if models_list else None


@app.route("/")
def index():
    return render_template(
        "index.html",
        model_ready=model is not None,
        yolo_ready=yolo_model is not None,
        dlib_ready=face_detector is not None,
    )


@app.route("/health")
def health():
    ollama_ok = False
    ollama_models = []
    try:
        ollama_models = get_ollama_models()
        ollama_ok = True
    except Exception:
        pass
    db_ok, db_err = db.check_db()
    return jsonify(
        weather_model=model is not None,
        yolo=yolo_model is not None,
        dlib=face_detector is not None,
        ollama={"reachable": ollama_ok, "url": OLLAMA_URL, "models": ollama_models},
        database={"connected": db_ok, "error": db_err},
    )


@app.route("/history")
def history():
    limit = request.args.get("limit", default=10, type=int)
    limit = max(1, min(limit, 50))
    items, err = db.get_recent_predictions(limit=limit)
    if err:
        return jsonify(items=[], connected=False, error=err), 503
    return jsonify(items=items, connected=True)


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify(error="Model cuaca belum ada. Jalankan 'python train.py' dulu."), 503

    file = request.files.get("image")
    if file is None or file.filename == "":
        return jsonify(error="Pilih foto dulu."), 400

    try:
        img = Image.open(io.BytesIO(file.read())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify(error="File itu bukan gambar yang bisa dibaca. Coba JPG atau PNG."), 400

    with torch.no_grad():
        probs = torch.softmax(model(preprocess(img).unsqueeze(0)), dim=1)[0]

    scores = sorted(
        ({"label": c, "score": float(p)} for c, p in zip(classes, probs)),
        key=lambda s: s["score"],
        reverse=True,
    )
    objects = detect_objects(img)
    faces = detect_faces(img)
    w, h = img.size
    pred_id = db.save_prediction(
        filename=file.filename or "upload.jpg",
        weather_label=scores[0]["label"],
        confidence=scores[0]["score"],
        scores=scores,
        objects=objects,
        faces=faces,
    )

    return jsonify(
        id=pred_id,
        saved=pred_id is not None,
        label=scores[0]["label"],
        confidence=scores[0]["score"],
        scores=scores,
        objects=objects,
        faces=faces,
        face_count=len(faces),
        image_size={"width": w, "height": h},
    )


@app.route("/chat", methods=["POST"])
def chat():
    payload = request.get_json(silent=True) or {}
    message = (payload.get("message") or "").strip()
    if not message:
        return jsonify(error="Pertanyaan tidak boleh kosong."), 400

    history = payload.get("history") or []
    weather_context = (payload.get("weather_context") or "").strip()

    try:
        chosen_model = resolve_ollama_model()
    except requests.RequestException:
        return jsonify(
            error="Ollama lokal belum berjalan di " + OLLAMA_URL + ". Jalankan Ollama dulu (misalnya: ollama serve).",
            source="unavailable",
        ), 503

    if not chosen_model:
        return jsonify(
            error="Tidak ada model Ollama yang terpasang. Jalankan misalnya: ollama pull llama3.2",
            source="unavailable",
        ), 503

    system_prompt = (
        "Kamu adalah asisten cuaca ramah berbahasa Indonesia untuk aplikasi web Langit. "
        "Jawab pertanyaan seputar cuaca, fenomena alam, atau foto yang dianalisis dengan ringkas, "
        "akurat, dan mudah dipahami."
    )
    if weather_context:
        system_prompt += f"\n\nKonteks saat ini:\n{weather_context}"

    messages = [{"role": "system", "content": system_prompt}]
    for item in history[-6:]:
        role = item.get("role")
        content = (item.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": message})

    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={"model": chosen_model, "messages": messages, "stream": False},
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        reply = (data.get("message") or {}).get("content", "").strip()
        if not reply:
            return jsonify(error="Ollama tidak mengembalikan jawaban.", source="error"), 502
        db.save_chat_log(message, reply, chosen_model, "ollama")
        return jsonify(reply=reply, model=chosen_model, source="ollama")
    except requests.RequestException as exc:
        return jsonify(
            error=f"Gagal menghubungi Ollama ({chosen_model}): {exc}",
            source="unavailable",
        ), 503


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="Fotonya terlalu besar. Maksimal 10 MB."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
