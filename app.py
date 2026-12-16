"""
Web klasifikasi cuaca + deteksi objek (YOLO), deteksi wajah (dlib), dan chat lokal (Ollama).

Jalankan:  python app.py
Buka:      http://127.0.0.1:5000
"""
import io
import os
import random
from pathlib import Path

BASE_DIR = Path(__file__).parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(BASE_DIR / ".ultralytics"))

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from flask import Flask, jsonify, render_template, request, send_from_directory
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
PROTOTYPES_PATH = BASE_DIR / "prototypes.pt"
THUMBS_DIR = BASE_DIR / "static" / "thumbs"
DATASET_ROOT = BASE_DIR / "dataset" / "Multi-class Weather Dataset"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
YOLO_MODEL_PATH = Path(os.environ.get("YOLO_MODEL", str(BASE_DIR / "yolov8n.pt")))
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "").strip()
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
EXTENDED_CLASSES = ("Storm", "Hail", "Snow")
SIM_THRESHOLD = 0.55
CONF_THRESHOLD = 0.50
INDOOR_OBJECTS = {
    "laptop", "keyboard", "mouse", "cell phone", "tv", "remote", "book",
    "bottle", "cup", "bowl", "fork", "knife", "spoon", "bed", "couch",
    "chair", "dining table", "toilet", "sink", "refrigerator", "oven",
    "microwave", "toaster", "pizza", "cake", "sandwich", "banana", "apple",
}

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


def load_prototypes():
    if not PROTOTYPES_PATH.exists():
        return None
    try:
        data = torch.load(PROTOTYPES_PATH, map_location="cpu")
        return data.get("centroids")
    except Exception:
        return None


model, classes, preprocess = load_model()
centroids = load_prototypes()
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
    for it in items:
        pid = it.get("id")
        if pid is not None and (THUMBS_DIR / f"{pid}.jpg").exists():
            it["thumb_url"] = f"/static/thumbs/{pid}.jpg"
    return jsonify(items=items, connected=True)


@app.route("/quiz/next")
def quiz_next():
    if model is None:
        return jsonify(error="Model belum siap."), 503
    if not DATASET_ROOT.exists():
        return jsonify(error="Folder dataset tidak ditemukan."), 404

    available = []
    for cls_dir in DATASET_ROOT.iterdir():
        if cls_dir.is_dir():
            imgs = [f for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in IMG_EXT]
            if imgs:
                available.append((cls_dir.name, imgs))
    if not available:
        return jsonify(error="Dataset kosong."), 404

    true_label, imgs = random.choice(available)
    chosen = random.choice(imgs)
    try:
        img = Image.open(chosen).convert("RGB")
        scores, _ = classify_weather(img)
        ai_label = scores[0]["label"]
        ai_conf = scores[0]["score"]
    except Exception:
        ai_label = true_label
        ai_conf = 1.0

    return jsonify(
        image_url=f"/quiz/image/{true_label}/{chosen.name}",
        true_label=true_label,
        ai_label=ai_label,
        ai_confidence=round(ai_conf, 4),
    )


@app.route("/quiz/image/<cls>/<path:filename>")
def quiz_image(cls, filename):
    target_dir = (DATASET_ROOT / cls).resolve()
    if target_dir.parent != DATASET_ROOT.resolve() or not target_dir.is_dir():
        return jsonify(error="Kelas tidak valid."), 404
    return send_from_directory(target_dir, filename)


def classify_weather(img: Image.Image) -> tuple[list[dict], float]:
    """Klasifikasi 7 jenis cuaca dan hitung kemiripan fitur terhadap dataset latih."""
    x = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        feat = model.features(x)
        feat = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
        logits = model.classifier(nn.functional.dropout(feat, p=0.0, training=False))
        probs = torch.softmax(logits, dim=1)[0]

        max_sim = 1.0
        if centroids is not None:
            feat_norm = F.normalize(feat, dim=1)
            sims = (feat_norm @ centroids.T)[0]
            max_sim = float(sims.max().item())

    base = {c: float(p) for c, p in zip(classes, probs)}
    missing = [c for c in EXTENDED_CLASSES if c not in base]
    if not missing:
        scores = sorted(
            ({"label": c, "score": s} for c, s in base.items()),
            key=lambda item: item["score"],
            reverse=True,
        )
        return scores, max_sim

    small = img.resize((128, 128), Image.Resampling.BILINEAR)
    rgb = np.asarray(small, dtype=np.float32) / 255.0
    cmax = rgb.max(axis=2)
    cmin = rgb.min(axis=2)
    sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
    val = cmax
    warmth = float(np.mean(rgb[:, :, 0] - rgb[:, :, 2]))

    mean_v = float(np.mean(val))
    dark_ratio = float(np.mean(val < 0.26))
    snow_white_ratio = float(np.mean((sat < 0.22) & (val > 0.72)))
    ice_speck_ratio = float(np.mean((sat < 0.22) & (val > 0.62) & (val <= 0.92)))
    lightning_ratio = float(np.mean((sat < 0.35) & (val > 0.90)))
    local_grad = float(np.mean(np.abs(np.diff(val, axis=0))) + np.mean(np.abs(np.diff(val, axis=1))))

    cloudy_rain = base.get("Cloudy", 0.0) + base.get("Rain", 0.0)

    # Salju: dominan putih cerah, saturasi rendah, tidak hangat (bukan sunrise/sunset)
    snow_cue = 0.0
    if snow_white_ratio > 0.34 and warmth < 0.06:
        snow_cue = min(0.85, (snow_white_ratio - 0.30) * 1.6) * max(0.35, 1.0 - base.get("Sunrise", 0.0))

    # Badai: langit/suasana sangat gelap + kilat atau kontras tinggi
    storm_cue = 0.0
    if mean_v < 0.42 and dark_ratio > 0.35 and warmth < 0.08:
        storm_base = (dark_ratio - 0.30) * 1.2 + (lightning_ratio * 2.5 if lightning_ratio > 0.005 else 0.0)
        storm_cue = min(0.85, storm_base) * max(0.35, cloudy_rain)

    # Hujan Es: tekstur butiran/gradasi tajam pada suasana hujan/mendung dingin
    hail_cue = 0.0
    if local_grad > 0.14 and ice_speck_ratio > 0.12 and 0.22 < mean_v < 0.72 and warmth < 0.05:
        hail_cue = min(0.80, (local_grad - 0.12) * 2.5 + (ice_speck_ratio - 0.10) * 1.2) * max(0.35, cloudy_rain)

    ext_scores = {
        "Storm": round(storm_cue, 4),
        "Hail": round(hail_cue, 4),
        "Snow": round(snow_cue, 4),
    }

    # Gabungkan dan normalisasi ke total 1.0
    combined = dict(base)
    ext_total = sum(ext_scores.values())
    scale = max(0.15, 1.0 - min(0.85, ext_total))
    for k in combined:
        combined[k] *= scale
    for k, v in ext_scores.items():
        if k not in combined:
            combined[k] = v

    total = sum(combined.values()) or 1.0
    scores = sorted(
        ({"label": c, "score": float(s / total)} for c, s in combined.items()),
        key=lambda x: x["score"],
        reverse=True,
    )
    return scores, max_sim


def is_out_of_dataset(top_conf: float, max_sim: float, objects: list[dict], faces: list[dict]) -> tuple[bool, str | None]:
    """Cek apakah gambar berasal dari domain dataset cuaca yang dilatih atau harus diblokir."""
    if max_sim < SIM_THRESHOLD or top_conf < CONF_THRESHOLD:
        return True, (
            f"Foto ditolak: gambar ini tidak cocok dengan dataset cuaca yang sudah dilatih "
            f"(kemiripan dataset {round(max_sim * 100)}%, keyakinan {round(top_conf * 100)}%)."
        )
    if faces and max_sim < 0.68:
        return True, (
            "Foto ditolak: terdeteksi foto wajah/potret di luar dataset cuaca yang sudah dilatih."
        )
    indoor_hits = [o["label"] for o in objects if o["label"] in INDOOR_OBJECTS]
    if indoor_hits and max_sim < 0.72:
        return True, (
            f"Foto ditolak: terdeteksi objek non-cuaca ({', '.join(dict.fromkeys(indoor_hits))}) "
            f"yang bukan bagian dari dataset cuaca."
        )
    return False, None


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

    scores, max_sim = classify_weather(img)
    objects = detect_objects(img)
    faces = detect_faces(img)
    blocked, block_reason = is_out_of_dataset(scores[0]["score"], max_sim, objects, faces)
    if blocked:
        return jsonify(
            error=block_reason,
            rejected=True,
            similarity=round(max_sim, 4),
            confidence=round(scores[0]["score"], 4),
        ), 422

    w, h = img.size
    pred_id = db.save_prediction(
        filename=file.filename or "upload.jpg",
        weather_label=scores[0]["label"],
        confidence=scores[0]["score"],
        scores=scores,
        objects=objects,
        faces=faces,
    )
    if pred_id is not None:
        try:
            THUMBS_DIR.mkdir(parents=True, exist_ok=True)
            thumb = img.copy()
            thumb.thumbnail((160, 120), Image.Resampling.LANCZOS)
            thumb.save(THUMBS_DIR / f"{pred_id}.jpg", format="JPEG", quality=85)
        except Exception:
            pass

    return jsonify(
        id=pred_id,
        saved=pred_id is not None,
        dataset_match=True,
        similarity=round(max_sim, 4),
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
        "Aplikasi ini mengenali 7 kelas cuaca dari dataset terlatih: Berawan (Cloudy), Hujan es (Hail), "
        "Hujan (Rain), Cerah (Shine), Salju (Snow), Badai (Storm), dan Matahari terbit (Sunrise). "
        "Jawab pertanyaan seputar cuaca, fenomena alam, atau hasil analisis foto dataset dengan ringkas, "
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
