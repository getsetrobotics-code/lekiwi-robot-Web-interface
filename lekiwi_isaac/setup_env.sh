#!/usr/bin/env bash
# Source this (do not execute):   source ~/lekiwi_isaac/setup_env.sh
# Sets up Isaac Sim 5.1's INTERNAL ROS 2 Humble bridge for the LeKiwi sim terminal.
#
# IMPORTANT: do NOT also `source /opt/ros/humble/setup.bash` in the same terminal.
# Isaac Sim 5.1 uses Python 3.11 with its own bundled Humble libs; the system
# Humble uses Python 3.10. Mixing them in one shell breaks rclpy / the bridge.
# Use a separate terminal for the ROS 2 nodes (teleop, recorder, rviz).

# --- strip any system ROS 2 from this shell (e.g. sourced from ~/.bashrc) -----------------
_lk_strip() {  # remove /opt/ros entries from a colon-separated list
  echo "$1" | tr ':' '\n' | grep -v '^/opt/ros' | grep -v '^$' | paste -sd: -
}
export PYTHONPATH="$(_lk_strip "${PYTHONPATH:-}")"
export LD_LIBRARY_PATH="$(_lk_strip "${LD_LIBRARY_PATH:-}")"
export PATH="$(_lk_strip "${PATH:-}")"
unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH ROS_PACKAGE_PATH ROS_LOCALHOST_ONLY
unset ROS_VERSION ROS_PYTHON_VERSION
unset -f _lk_strip

export LEKIWI_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ISAAC_PATH="${ISAAC_PATH:-$HOME/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64}"

export ROS_DISTRO=humble
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}${ISAAC_PATH}/exts/isaacsim.ros2.bridge/humble/lib"

# Isaac's python launcher (functions, not aliases, so they work in scripts too)
lekiwi_py() { "${ISAAC_PATH}/python.sh" "$@"; }
export -f lekiwi_py 2>/dev/null || true

if [ ! -x "${ISAAC_PATH}/python.sh" ]; then
  echo "[lekiwi] WARNING: ${ISAAC_PATH}/python.sh not found. Set ISAAC_PATH first." >&2
fi
echo "[lekiwi] ISAAC_PATH=${ISAAC_PATH}"
echo "[lekiwi] LEKIWI_ROOT=${LEKIWI_ROOT}  ROS_DISTRO=${ROS_DISTRO}  RMW=${RMW_IMPLEMENTATION}  DOMAIN=${ROS_DOMAIN_ID}"
