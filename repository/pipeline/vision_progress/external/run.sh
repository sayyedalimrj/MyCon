#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
if test -d kit/finish;then export MYCON_PATH="$PWD/kit/finish"; export HEAD_JSON="${HEAD_JSON:-kit/finish/vision_progress/offline/head.json}";fi
export PYTHONPATH="${MYCON_PATH:-$(pwd)/../..}:${PYTHONPATH:-}"
mkdir -p results
python code/acquire.py
python code/ifc_index.py rest.ifc results
python code/scan.py ref.zip fast
python code/scan.py uc.zip uc
python code/score.py
python code/audit.py
python code/check.py
python code/stereo.py code/control.json frames video_out rw.mp4
if test -f "${DINO:-kit/weights/dino.onnx}"; then
 python code/offline.py code/video.py "${DINO:-kit/weights/dino.onnx}" "${HEAD_JSON:--}"
 python code/offline.py code/sweep.py "${DINO:-kit/weights/dino.onnx}" rw.mp4
else
 echo 'No encoder supplied. Geometry only. See README for DINO weights.'
fi
if test -x llama/llama-mtmd-cli;then bash code/vlm.sh;fi
if test -f video_out/diagnostic.json;then python code/dashboard.py;fi
