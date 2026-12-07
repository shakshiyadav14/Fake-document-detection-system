import base64, io, json, os

import numpy as np
import torch
from flask import Flask, jsonify, request, send_file
from PIL import Image

from model import AutoEncoder

BASE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(BASE, "config.json")))
SIZE = int(CFG["image_size"])
THRESHOLD = float(CFG["threshold"])
ALLOWED = {"jpg", "jpeg"}

model = AutoEncoder()
model.load_state_dict(torch.load(os.path.join(BASE, CFG["weights"]), map_location="cpu"))
model.eval()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB


def to_tensor(img: Image.Image):
    img = img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0), img


def png_b64(arr_uint8):
    buf = io.BytesIO()
    Image.fromarray(arr_uint8).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def heatmap(err):  # err: HxW float -> RGB uint8 (dark -> orange -> yellow)
    e = err / (err.max() + 1e-8)
    r = np.clip(e * 2.0, 0, 1)
    g = np.clip(e * 2.0 - 0.8, 0, 1)
    b = np.clip(0.25 - e, 0, 1) * 1.2
    return (np.stack([r, g, b], -1) * 255).astype(np.uint8)


@app.route("/")
def index():
    for p in (os.path.join(BASE, "templates", "index.html"), os.path.join(BASE, "index.html")):
        if os.path.exists(p):
            return send_file(p, mimetype="text/html")
    return "index.html not found - put it next to app.py or in a 'templates' folder.", 500


@app.route("/predict", methods=["POST"])
def predict():
    f = request.files.get("image")
    if not f or not f.filename:
        return jsonify(error="No file uploaded."), 400
    if f.filename.rsplit(".", 1)[-1].lower() not in ALLOWED:
        return jsonify(error="Only .jpg / .jpeg images are supported."), 400
    try:
        img = Image.open(f.stream)
        if img.format != "JPEG":
            return jsonify(error="File is not a valid JPEG image."), 400
        x, resized = to_tensor(img)
    except Exception:
        return jsonify(error="Could not read the image."), 400

    with torch.no_grad():
        recon = model(x)
    err_map = ((recon - x) ** 2).mean(1)[0].numpy()
    score = float(err_map.mean())
    fake = score > THRESHOLD
    # confidence-ish: how far the score is from the threshold, squashed to 50-100%
    ratio = score / THRESHOLD
    conf = 50 + 50 * min(abs(np.log(ratio)) / np.log(3), 1.0)

    return jsonify(
        label="FAKE" if fake else "GENUINE",
        score=score,
        threshold=THRESHOLD,
        confidence=round(float(conf), 1),
        original=png_b64(np.asarray(resized)),
        reconstruction=png_b64((recon[0].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)),
        heatmap=png_b64(heatmap(err_map)),
    )


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="File too large (max 10 MB)."), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)