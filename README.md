# LeKiwi robot: web control, VSLAM, 3D map, self-driving, ROS 2 and Isaac Sim

Software for a real [LeKiwi](https://github.com/SIGRobotics-UIUC/LeKiwi): a three-wheeled omnidirectional base with an SO-101-type arm and two USB cameras.
A Jetson Orin on the robot runs the motors and cameras. A laptop does the rest: a control page in the browser, object detection, mapping, self-driving, ROS 2, and a copy of the robot in Isaac Sim that follows the real one live.

![The real robot picks up a cube, drives a little and puts it down](media/real_pick_and_place.gif)

*The real robot picks up a cube by itself, drives 10 cm and puts it down. Left: base camera, with the room blurred. Right: wrist camera. Twice the real speed.*

![3D map of the real room](media/real_3d_map.gif)

*3D map of a real room, built from the robot's single base camera, 7 cm above the floor.*

## What it does

| Feature | How | Tested on |
|---|---|---|
| Drive the base and arm from the browser | keyboard and sliders, STOP button, speed limits | real robot |
| Live view of both cameras | reconnects by itself | real robot |
| Object detection | YOLO26n | real robot |
| Automatic camera calibration | a cube on the floor and one full turn | real robot |
| Position and map | own planar VSLAM: ORB landmarks, wheel odometry, bundle adjustment, loop closing | real robot, accuracy measured in simulation |
| Coloured 3D map | Depth Anything 3 Metric Large, corrected with the floor, fused into one surface (TSDF) | real robot |
| Follow a person | YOLO, stays about 1 m away | real robot, including backing away when you come close |
| Click the map to drive there | A\*, Dijkstra, Theta\* or RRT\*, with route following or DWA | simulation |
| Explore the room | drives to the open edges of the map | simulation |
| Pick up a cube | finds it by colour, uses arm poses you teach it | real robot |
| Collect training samples | 3 rounds of pick up, drive 10 cm, put down; saved as a [LeRobot](https://github.com/huggingface/lerobot) dataset | real robot, 3 of 3 rounds |
| ROS 2 (Humble) | state, cameras, map and 3D map out; driving and arm commands in | data out on the real robot, commands in simulation |
| Isaac Sim 5.1 twin | copies the real robot's pose, arm and 3D map | real robot |

## Pictures and videos

**Real robot**

![Following a person](media/real_follow_person.gif)

*Follow person: it backs away at 0.7 m, then keeps about 1 m.*

| Control page | Isaac Sim twin with the 3D map |
|---|---|
| ![Control page](media/page_real_robot.jpg) | ![Isaac Sim twin](media/isaac_twin_3d_map.jpg) |

- [real_pick_and_place.mp4](media/real_pick_and_place.mp4): one whole round of pick up, drive and put down (2x speed)
- [real_follow_person.mp4](media/real_follow_person.mp4): following a person for 5 seconds
- [real_3d_map.mp4](media/real_3d_map.mp4): the 3D map from all sides
- [real_camera_turn.mp4](media/real_camera_turn.mp4): what the base camera sees during the calibration turn (sped up)
- [isaac_twin_obstacles.jpg](media/isaac_twin_obstacles.jpg): the twin with the earlier, simple obstacle map

**Simulated robot**, driving itself to a point clicked on the map:

![The robot drives itself in simulation](media/sim_drives_itself.gif)

Video: [sim_drives_itself.mp4](media/sim_drives_itself.mp4). The page's [top view](media/sim_page_top.jpg) and [3D view](media/sim_page_3d_turned.jpg) of the simulated room.

## How it fits together

```
 Robot: Jetson Orin                       Laptop
+----------------------+   Wi-Fi/LAN   +--------------------------------+
| LeRobot LeKiwi host  |  ZMQ 5555/6   | lekiwi_control/server.py       |---> browser, 127.0.0.1:8000
| motors, 2 cameras    | <-----------> | YOLO, VSLAM, 3D map, autopilot |
+----------------------+               +---------------+----------------+
                                                       | ZMQ 5565/6, this laptop only
                                       +---------------v----------------+
                                       | ROS 2 bridge, /lekiwi_real/... |---> RViz, your own nodes
                                       +---------------+----------------+
                                                       |
                                       +---------------v----------------+
                                       | Isaac Sim twin                 |
                                       +--------------------------------+
```

The control page is the only program that commands the robot. ROS 2 can move it only after you allow it on the page.

| Folder | Contents |
|---|---|
| [`lekiwi_control/`](lekiwi_control/README.md) | control page, detection, mapping, navigation, calibration, tests |
| [`lekiwi_isaac/`](lekiwi_isaac/README.md) | Isaac Sim twin and simulation, ROS 2 packages, robot model |
| `orin/` | start script, arm calibration and LeRobot changes for the Jetson |
| `media/` | pictures and videos |

## Install

Used on Ubuntu 22.04 with an RTX 4050 laptop GPU (6 GB). The control page needs about 1.5 GB of graphics memory with the 3D map, Isaac Sim about 2.5 GB more.

### 1. Robot (Jetson Orin)

Install [LeRobot](https://github.com/huggingface/lerobot) with its `lekiwi` extra in a conda environment called `lerobot`, with the code in `~/lerobot`. Then copy the files over, from this repo on the laptop:

```bash
scp orin/start_lekiwi.sh orin/lerobot_lekiwi.patch orin@ROBOT_IP:~/
ssh orin@ROBOT_IP 'cd ~/lerobot && git checkout 56b43cc88844cab4f231cf370a6c8eb8103bc9b8 && git apply ~/lerobot_lekiwi.patch'
```

The patch adds retries for lost motor replies, a switch that reverses forward and backward, and the option to run without cameras.

In `start_lekiwi.sh`, replace `YOUR_BOARD_SERIAL`, and change `PORT`, `FRONT` and `WRIST` to match your motor board and cameras (see `ls /dev/serial/by-id /dev/v4l/by-id`).

`orin/my_lekiwi.json` is **this** arm's calibration and belongs in `~/.cache/huggingface/lerobot/calibration/robots/lekiwi/`. Do not use it on another robot: calibrate that one with LeRobot.

### 2. Laptop

```bash
conda create -n lerobot_yolo python=3.12
conda activate lerobot_yolo
pip install -r requirements.txt
./setup.sh          # links ~/lekiwi_control and ~/lekiwi_isaac, downloads the models (1.4 GB)
```

Set the robot's address in `lekiwi_control/config.json`: replace `ROBOT_IP` there and in the commands here.

### 3. ROS 2 and Isaac Sim (optional)

Needs ROS 2 Humble, and Isaac Sim 5.1 in `~/Downloads/isaac-sim-standalone-5.1.0-linux-x86_64` (or set `ISAAC_PATH`).

```bash
source /opt/ros/humble/setup.bash
cd ~/lekiwi_isaac/ros2_ws && colcon build --symlink-install
```

## Run

**Support the arm before you start or stop the robot's program: the motors switch on at the start, and the arm goes limp when it ends.**

```bash
ssh -t orin@ROBOT_IP '~/start_lekiwi.sh'   # 1. robot
~/lekiwi_control/run.sh                        # 2. control page, then open http://127.0.0.1:8000
~/lekiwi_isaac/run_ros.sh                      # 3. optional: ROS 2 (add rviz:=true for a 3D view)
~/lekiwi_isaac/run_twin.sh                     # 4. optional: Isaac Sim twin
```

On the page:

1. Click **Enable control**. Drive with `w` `a` `s` `d`. **Space or STOP stops the robot.**
2. The first time, and after moving the base camera, use **Calibrate the camera**. The page explains where to put the cube.
3. Turn slowly on the spot, then drive around. The map grows as you go; **3D view** shows it in colour and **Save map** writes a `.ply` file.
4. Try **Follow person**, or click the map to send the robot there.

## Known limits

- **Obstacle distances beyond about 1 m are unreliable.** In a test on real pictures, someone about 2 m away was measured anywhere from 0.6 to 2.4 m. Stay close with a finger on Space whenever the robot drives itself.
- **The 3D map shows the room but is not for measuring.** In the same pictures, that person was mostly within 25% of the true distance, once 47% too near. The correction was tuned on those pictures, so other rooms may be worse.
- The robot sees only what the base camera sees: nothing behind or beside it. It can miss glass, thin legs, cables, stairs and drops.
- There is no obstacle detection while ROS 2 drives. Anyone on the network with the same `ROS_DOMAIN_ID` can send commands while **ROS 2 control** is on.
- The page has no login. It listens on this laptop only.

## Tests

They use a simulated robot, never the real one. For example:

```bash
cd ~/lekiwi_control; PY=~/miniconda3/envs/lerobot_yolo/bin/python
$PY tests/test_control.py                    # speed limits and stopping
$PY tests/test_navigation.py                 # planners and driving
$PY tests/auto_test.py goto /tmp/lekiwi      # drives itself through the page
$PY tests/browser_test.py /tmp/lekiwi_ui     # the page in Chrome
$PY tests/test_dense.py 0                    # 3D map
$PY tests/sample_test.py /tmp/lekiwi         # collects a sample dataset
```

## Not in this repo

- Model files: `setup.sh` downloads them.
- `calibration_shots.npz`, the raw pictures of the last calibration, because a person is visible in them.
- ROS 2 build folders.
- The robot's network address, saved room maps and recorded samples. The room is blurred in the camera pictures and videos.

## Contributors

**Arun M.** ([@dreamerarun](https://github.com/dreamerarun))<br>
Head of AI Robotics & Developer Relations — GetSetRobotics

- Project lead: chose the features and set the direction, from web control to self-driving and the Isaac Sim twin
- Robot hardware: motors, cameras and Jetson Orin setup
- Isaac Sim and ROS 2 base project in `lekiwi_isaac/`
- Camera calibration, teaching the arm poses, and testing on the real robot
- Real-robot recordings: pick and place, and following a person

## License

Copyright (C) 2026 GetSetRobotics

This project is licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0), because the control page uses Ultralytics YOLO, which has the same license. You may use, change and share it, including commercially. If you share it, or let others use a changed version over a network, you must offer them its source code under the same license.

These parts are under the [Apache License 2.0](LICENSES/Apache-2.0.txt) instead:

- `lekiwi_isaac/ros2_ws/src/`: the ROS 2 packages
- `lekiwi_isaac/assets/lekiwi/`: the robot model, converted to USD from the LeKiwi project's URDF
- `orin/lerobot_lekiwi.patch`: changes to LeRobot

The AI models that `setup.sh` downloads are not part of this repo and keep their own licenses.

## Credits

[LeRobot](https://github.com/huggingface/lerobot), [LeKiwi](https://github.com/SIGRobotics-UIUC/LeKiwi) (the robot model in `lekiwi_isaac/assets` was converted from its URDF), [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3), Depth Anything 2, [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
