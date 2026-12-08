"""Web app: upload a motion-blurred photo, get a deblurred image back.

Run:  .venv/bin/python app.py   then open http://127.0.0.1:5050
"""
import base64
import os

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory

from deblur import ocr
from deblur.core import auto_strength, deblur

MAX_SIDE = 1600  # keep FFTs fast on phone photos

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
HERE = os.path.dirname(os.path.abspath(__file__))


def _encode(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def _opt_float(name):
    v = request.form.get(name, "")
    return float(v) if v not in ("", "auto", None) else None


@app.get("/")
def index():
    samples = sorted(f for f in os.listdir(os.path.join(HERE, "samples")) if "blur" in f)
    return render_template("index.html", samples=samples)


@app.get("/samples/<path:name>")
def sample(name):
    return send_from_directory(os.path.join(HERE, "samples"), name)


@app.post("/api/deblur")
def api_deblur():
    f = request.files.get("image")
    if not f:
        return jsonify(error="no image uploaded"), 400
    data = np.frombuffer(f.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify(error="could not read that file as an image"), 400
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    try:
        out, est = deblur(img, length=_opt_float("length"), angle=_opt_float("angle"),
                          strength=_opt_float("strength"))
    except Exception as e:  # surface errors to the UI instead of a blank page
        return jsonify(error=str(e)), 500
    strength = _opt_float("strength")
    plates = None
    if ocr.available():
        before, after = ocr.read_plate(img), ocr.read_plate(out)
        def key(r):  # prefer readings that fit the plate format, then confidence
            return (bool(r.text), r.valid, r.conf)
        pick = "deblurred" if key(after) >= key(before) else "input"

        def info(r):
            return {"text": r.text, "raw": r.raw, "ocr_text": r.ocr_text, "conf": round(r.conf, 2),
                    "valid": r.valid, "corrected": r.corrected}
        plates = {"input": info(before), "deblurred": info(after), "best": pick}
        img_show, out_show = ocr.draw(img, before, (0, 160, 255)), ocr.draw(out, after)
    else:
        img_show, out_show = img, out
    return jsonify(
        result=_encode(out),
        result_boxed=_encode(out_show),
        input=_encode(img_show),
        plates=plates,
        length=est.length,
        angle=est.angle,
        strength=round(strength if strength is not None else auto_strength(est.length), 4),
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5050)), debug=False)
