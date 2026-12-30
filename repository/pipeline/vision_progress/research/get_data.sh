#!/usr/bin/env bash
set -euo pipefail
mkdir -p da3 data/clip data/eth
get(){ if [ ! -s "$2" ];then curl --retry 3 -LfS "$1" -o "$2.part";mv "$2.part" "$2";fi; }
case "${1:-weights}" in
tum)
 for name in desk desk2 plant teddy xyz floor 360 rpy;do
   root="data/$name"; if [ "$name" = desk ];then root=desk;fi
   get "https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_$name.tgz" "data/$name.tgz"
   mkdir -p "$root"
   tar -xzf "data/$name.tgz" -C "$root" --strip-components=1
 done ;;
eth)
 for x in undistorted scan_eval;do
   get "https://www.eth3d.net/data/pipes_dslr_$x.7z" "data/pipes_dslr_$x.7z"
   7z x -aos -odata/eth "data/pipes_dslr_$x.7z"
 done ;;
weights)
 for x in config.json model.safetensors;do get "https://huggingface.co/depth-anything/DA3-SMALL/resolve/main/$x" "da3/$x";done
 get https://huggingface.co/Xenova/dinov2-small/resolve/c2bb04a51fab207c420665f1946016107bffc701/onnx/model.onnx data/dino.onnx
 for x in tokenizer.json onnx/vision_model_quantized.onnx onnx/text_model_quantized.onnx;do get "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/$x" "data/clip/${x##*/}";done
 sha256sum -c "$(dirname "$0")/weights.sha256" ;;
*) exit 2 ;;
esac
