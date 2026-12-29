"""Build the local single-file viewer. No video or project manifest is embedded."""

from pathlib import Path
import base64, html, hashlib, sys, json

u = Path(__file__).resolve().parent
js = Path("node_modules/onnxruntime-web/dist")
model = Path(sys.argv[1]).read_bytes()
assert (
    hashlib.sha256(model).hexdigest()
    == "83141175ec78b4ff9a2bb58a4c7c264ba0054d1c2e122e5a8114b79a8d4179ea"
)


def enc(x):
    return base64.b64encode(x).decode()


notice = (
    "DINOv2 Small | Meta AI | https://huggingface.co/Xenova/dinov2-small\n"
    + (u / "DINO_LICENSE").read_text()
    + "\nONNX Runtime Web 1.20.1 | https://github.com/microsoft/onnxruntime\n"
    + (u / "ORT_LICENSE").read_text()
)
s = (u / "ui.html").read_text()
labels = json.loads((u / "head.json").read_text())["classes"]
if labels != ["deck", "masonry", "opening", "rough_floor", "steel_beam", "steel_frame"]:
    raise ValueError(
        "Adapt the display labels and documentation before building a changed vocabulary"
    )
for k, v in dict(
    LICENSE=html.escape(notice),
    ORT=(js / "ort.wasm.min.js").read_text(),
    APP=(u / "app.js").read_text(),
    HEAD=(u / "head.json").read_text(),
    MODULE=enc((js / "ort-wasm-simd-threaded.mjs").read_bytes()),
    WASM=enc((js / "ort-wasm-simd-threaded.wasm").read_bytes()),
    WEIGHTS=enc(model),
).items():
    assert s.count("__" + k + "__") == 1
    s = s.replace("__" + k + "__", v + "\n")
Path(sys.argv[2]).write_text(s)
