# Offline screening
Run from the directory containing pipeline. The UI supports the six named classes in build.py and an optional user-selected positive vs negative material search. Adapt the label list and training disclosure in ui.html, app.js, build.py before deploying a different vocabulary. No private images, annotations, fitted weights or third-party binaries are committed.

1. Install pixel requirements. Download https://huggingface.co/Xenova/dinov2-small/resolve/main/onnx/model.onnx and verify SHA256 83141175ec78b4ff9a2bb58a4c7c264ba0054d1c2e122e5a8114b79a8d4179ea.
2. Use the reference format from SURVEY.md. Keep evaluation sites and images out of training. Run the following in a fresh directory or remove the reference to an already fitted output head if reusing the supplied private training result.

    python -m pipeline.vision_progress.offline.train images regions.json model.onnx cache pipeline/vision_progress/offline/head.json
    npm install --no-save onnxruntime-web@1.20.1
    python pipeline/vision_progress/offline/build.py model.onnx MyCON_NewVideo.html

Open locally in a current desktop browser. Browser results are approximate token labels, distinct from cross-fitted survey metrics. Keep the two bundled license notices. A local target search is interactive and carries no approved quantity. The surface tool assumes a flat, unobstructed rectangle, correct corner order and user supplied lengths.
