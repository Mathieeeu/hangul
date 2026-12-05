"""
Serveur web
"""

import base64
import io
import numpy as np
from flask import Flask,jsonify,render_template, request
from PIL import Image
from predict import DEFAULT_MODEL, Predictor
from preprocess import normalize

app = Flask(__name__)
predictor = Predictor(DEFAULT_MODEL)


def decode_data_url(data_url: str) -> np.ndarray:
    """'data:image/png;base64,....' (envoyé par le canvas) -> niveaux de gris dans [0, 1]"""
    png = base64.b64decode(data_url.split(",", 1)[1])
    img = Image.open(io.BytesIO(png)).convert("RGBA")
    white = Image.new("RGBA", img.size, "white")
    gray = Image.alpha_composite(white, img).convert("L")
    return np.asarray(gray, dtype=np.float32) / 255

def encode_png(img: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()



@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    gray = decode_data_url(request.json["image"])
    img = normalize(1 - gray)  # 1-gris : l'encre devient 1, le fond 0
    if img is None:
        return jsonify({"empty": True})
    return jsonify({
        "empty": False,
        "predictions": predictor.predict(img, k=5),
        "preview": encode_png(img),  # ce que "voit" le réseau (64x64)
    })

if __name__ == "__main__":
    port = 5101
    print(f"http://localhost:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
