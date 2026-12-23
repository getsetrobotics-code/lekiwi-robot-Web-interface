#!/usr/bin/env bash
# Real LeKiwi -> ROS 2. Needs the control page (~/lekiwi_control/run.sh). Extra: rviz:=true
source /opt/ros/humble/setup.bash
source "$(dirname "$(readlink -f "$0")")/ros2_ws/install/setup.bash"
exec ros2 launch lekiwi_connector real.launch.py "$@"
