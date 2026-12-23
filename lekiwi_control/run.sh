#!/usr/bin/env bash
# Start the control page on the laptop. Start the robot first: ssh -t orin@ROBOT_IP '~/start_lekiwi.sh'
cd "$(dirname "$0")" && exec "$HOME/miniconda3/envs/lerobot_yolo/bin/python" server.py "$@"
