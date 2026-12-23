#!/usr/bin/env bash
# Drive the REAL robot over ROS 2 from this terminal.
source /opt/ros/humble/setup.bash
source "$(dirname "$(readlink -f "$0")")/ros2_ws/install/setup.bash"
exec ros2 run lekiwi_connector keyboard
