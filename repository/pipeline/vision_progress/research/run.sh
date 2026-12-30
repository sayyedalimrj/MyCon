#!/usr/bin/env bash
# Run in a separate data directory. No source material is written back.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$here/../..:$PWD/Depth-Anything-3/src:$PWD/dasrc:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
mkdir -p out/log
exec > >(tee -a out/log/run.log) 2>&1
date -u
python -V
python -m pip freeze > out/log/environment.txt
sha256sum "$here"/*.py > out/log/code.txt
run(){ python -u "$here/$1.py" "${@:2}"; }
mode="${1:-test}"
case "$mode" in
test) run test_validation_r6 -v ;;
tum)
  # One engine per process and batch for meaningful memory accounting.
  for batch in "desk" "data/desk2 data/plant data/teddy" "data/xyz data/floor data/360 data/rpy"; do
    for m in sfm da3; do run reconstruct_dense "$m" $batch; done
  done
  for x in evaluate_dense compare attitude summarize;do run "$x";done ;;
eth) for x in sfm da3 evaluate;do run eth "$x";done ;;
local) run localize;python -c "import sys; sys.path.insert(0,sys.argv[1]);import temporal;temporal.benchmark()" "$here" ;;
room)
  sha256sum -c "$here/weights.sha256"
  for m in semantic sfm da3;do run replay_clip "$m";done
  for m in semantic geometry_audit anchors change progress temporal; do run "$m";done ;;
results) run summarize;run figures ;;
all) for x in test tum eth room local results;do bash "$here/run.sh" "$x";done ;;
*) echo 'test | tum | eth | local | room | results | all';exit 2 ;;
esac
