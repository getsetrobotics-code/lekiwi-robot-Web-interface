#!/usr/bin/env bash
# Laptop setup: links the two folders into your home folder and downloads the models (about 1.4 GB). Safe to run again.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-$HOME/miniconda3/envs/lerobot_yolo/bin/python}"
[ -x "$PYTHON" ] || { echo "Python not found: $PYTHON (see README, Install)" >&2; exit 1; }
for d in lekiwi_control lekiwi_isaac; do
  if [ -e "$HOME/$d" ]; then echo "keeping the existing ~/$d"; else ln -s "$HERE/$d" "$HOME/$d"; echo "linked ~/$d"; fi
done
get() { [ -s "$2" ] || { mkdir -p "$(dirname "$2")"; curl -fL --retry 3 -o "$2.part" "$1"; mv "$2.part" "$2"; }; }
cd "$HERE/lekiwi_control"
get https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt weights/yolo26n.pt
get https://huggingface.co/depth-anything/DA3METRIC-LARGE/resolve/main/config.json da3/METRIC/config.json
get https://huggingface.co/depth-anything/DA3METRIC-LARGE/resolve/main/model.safetensors da3/METRIC/model.safetensors
if [ ! -d da3/repo/src ]; then
  git clone https://github.com/ByteDance-Seed/Depth-Anything-3 da3/repo
  git -C da3/repo checkout -q 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
fi
[ -d da3/deps/omegaconf ] || "$PYTHON" -m pip install --target da3/deps omegaconf==2.3.0 addict==2.4.0
echo "Done."
