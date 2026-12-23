#!/usr/bin/env bash
# Start the LeKiwi host on the Orin. Motors switch on as soon as it connects.
#   ./start_lekiwi.sh               both cameras
#   ./start_lekiwi.sh --no-cameras  motors only
# Any other arguments are passed on to lekiwi_host.
set -euo pipefail
PYTHON="${PYTHON:-$HOME/miniconda3/envs/lerobot/bin/python}"
PORT=/dev/serial/by-id/usb-1a86_USB_Single_Serial_YOUR_BOARD_SERIAL-if00
FRONT=/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB2.0_CAM1_USB2.0_CAM1-video-index0
WRIST=/dev/v4l/by-id/usb-Ausha_Webcam_Ausha_Webcam-video-index0

need() { [ -e "$2" ] || { echo "$1 not found: $2" >&2; exit 1; }; }
need "Motor board" "$PORT"
if [ "${1:-}" = "--no-cameras" ]; then
  shift
  CAMS=(--robot.use_cameras=false)
else
  need "Base (front) camera" "$FRONT"
  need "Wrist camera" "$WRIST"
  # Brighter base camera for dim rooms (camera default: 0)
  v4l2-ctl -d "$FRONT" --set-ctrl=gain="${FRONT_GAIN:-50}" || echo "could not set the camera gain" >&2
  # Rotations and sizes match LeRobot's LeKiwi defaults, which the laptop client expects.
  CAMS=("--robot.cameras={front: {type: opencv, index_or_path: $FRONT, width: 640, height: 480, fps: 30, fourcc: MJPG, rotation: 180}, wrist: {type: opencv, index_or_path: $WRIST, width: 480, height: 640, fps: 30, fourcc: MJPG, rotation: 90}}")
fi
cd "$HOME/lerobot"
exec "$PYTHON" -m lerobot.robots.lekiwi.lekiwi_host --robot.id=my_lekiwi --robot.port="$PORT" --robot.invert_forward=true "${CAMS[@]}" "$@"
