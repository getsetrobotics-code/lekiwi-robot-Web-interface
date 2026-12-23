# LeKiwi + Isaac Sim 5.1 + ROS 2 Humble

Self-contained and isolated: lives in `~/lekiwi_isaac`, adds only `/World/LeKiwi`, `/World/LeKiwiGraph`
(and `/World/LeKiwiTask` for the test scene), ROS topics under `/lekiwi/*`, and a ROS package
`lekiwi_teleop`. It never edits your warehouse repo or its stages.

## 0. One-time setup
```bash
cp -r lekiwi_isaac ~/lekiwi_isaac
# (Isaac install path default: ~/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64; override with ISAAC_PATH)

# Get the URDF + meshes (keep folder structure):
git clone https://github.com/SIGRobotics-UIUC/LeKiwi ~/LeKiwi_src

# Terminal A (Isaac env, NO system ROS sourced):
source ~/lekiwi_isaac/setup_env.sh
lekiwi_py ~/lekiwi_isaac/scripts/import_lekiwi_urdf.py --urdf ~/LeKiwi_src/URDF/<the .urdf file>
lekiwi_py ~/lekiwi_isaac/scripts/lekiwi_sim.py --list-joints    # confirm joint names vs config/lekiwi.yaml

# Terminal B (system ROS 2 Humble):
source /opt/ros/humble/setup.bash
cd ~/lekiwi_isaac/ros2_ws && colcon build --symlink-install && source install/setup.bash
```

## 1. Run
```bash
# Terminal A
source ~/lekiwi_isaac/setup_env.sh
lekiwi_py ~/lekiwi_isaac/scripts/lekiwi_sim.py --task pickplace            # GUI
lekiwi_py ~/lekiwi_isaac/scripts/lekiwi_sim.py --task pickplace --headless # lighter on 6 GB VRAM
lekiwi_py ~/lekiwi_isaac/scripts/lekiwi_sim.py --scene /path/to/warehouse.usd   # inside your warehouse

# Terminal B
source /opt/ros/humble/setup.bash && source ~/lekiwi_isaac/ros2_ws/install/setup.bash
ros2 run lekiwi_teleop keyboard_teleop
ros2 topic list | grep lekiwi
```
Quick test without the keyboard node:
```bash
ros2 topic pub -r 10 /lekiwi/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.2}}"
```

## 2. Topics
| Topic | Type | Direction |
|---|---|---|
| /lekiwi/cmd_vel | geometry_msgs/Twist | in (vx, vy, wz) |
| /lekiwi/arm_cmd | sensor_msgs/JointState | in (arm joint names + position, rad) |
| /lekiwi/joint_states | sensor_msgs/JointState | out |
| /lekiwi/odom | nav_msgs/Odometry | out |
| /lekiwi/front/image_raw, /lekiwi/wrist/image_raw | sensor_msgs/Image | out |
| /clock | rosgraph_msgs/Clock | out |

## 3. Record demos for VLA fine-tuning
```bash
ros2 run lekiwi_teleop episode_recorder --ros-args -p task:="pick up the red cube"
ros2 topic pub --once /lekiwi/recorder/cmd std_msgs/msg/String "{data: start}"   # ...teleop...
ros2 topic pub --once /lekiwi/recorder/cmd std_msgs/msg/String "{data: stop}"
```
Writes `~/lekiwi_isaac/data/episode_XXXX.npz` (front, wrist, state, action, t, joint_names, task).
Convert to LeRobot dataset format with a small script when you pick your VLA (SmolVLA, pi0, OpenVLA...).

## 4. Known caveats
- Untested on your machine: written against Isaac Sim 5.1 APIs (`isaacsim.*` extensions). If a node
  type or attribute errors, the message names it; the OmniGraph block in `lekiwi_sim.py` is the
  only place to adjust.
- Joint names in the LeKiwi URDF may differ from LeRobot's names. Use `--list-joints`, then edit
  the regexes in `config/lekiwi.yaml` and `DEFAULT_ARM` in `keyboard_teleop.py` (or pass
  `-p arm_joint_names:="[...]"`).
- Base is chassis-velocity driven (holonomic) with correctly spinning wheels, not roller physics.
- Gripper grasp quality depends on the URDF's collision meshes and friction; for RL you will likely
  want to add a physics material to the gripper and cube.
- 6 GB VRAM: keep cameras at 320x240, use `--headless` for data collection/RL, and avoid loading
  the full warehouse together with many parallel envs.

## 5. The real robot: ROS 2 and a live twin in Isaac Sim
The control page (`~/lekiwi_control/run.sh`) is the only program that talks to the robot. Everything here goes through it.
```bash
~/lekiwi_isaac/run_ros.sh            # real robot -> ROS 2; add rviz:=true for a 3D view with cameras and map
~/lekiwi_isaac/run_twin.sh           # Isaac Sim robot copies the real one; also --headless, --scene file.usd
~/lekiwi_isaac/run_keyboard.sh       # drive the real robot over ROS 2
```
| Topic (`/lekiwi_real/...`) | Type | Direction |
|---|---|---|
| cmd_vel | geometry_msgs/Twist, m/s and rad/s | in |
| arm_cmd | sensor_msgs/JointState, radians, any of the arm joints | in |
| joint_states, odom, pose, map, ros_control | JointState, Odometry, PoseStamped, OccupancyGrid, Bool | out |
| cloud | sensor_msgs/PointCloud2, the coloured 3D map | out |
| front/image_raw, wrist/image_raw (and /compressed) | Image, CompressedImage | out |

* Commands count only after **Enable control** and **ROS 2 control** on the page. STOP, Space or any drive key takes over; the wheels stop 0.4 s after the last cmd_vel.
* No obstacle detection while ROS 2 drives. Any computer on the network with the same ROS_DOMAIN_ID can send commands while ROS 2 control is on.
* The simulated robot keeps its own topics under `/lekiwi`, so its keyboard node cannot move the real one.
* The twin shows the page's 3D map as coloured blocks (`/World/RealRoom`); until there is one, orange blocks show the obstacles.
* The twin copies positions and has no physics. It never sends commands.
* After recalibrating the arm, update `STEPS` in `ros2_ws/src/lekiwi_connector/lekiwi_connector/joints.py`.
* Tests, simulated robot only: `test/test_joints.py`, `test/end_to_end.py OUTDIR` in the package.
