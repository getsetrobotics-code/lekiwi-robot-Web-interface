# LeKiwi control page

1. Robot (motors switch on): `ssh -t orin@ROBOT_IP '~/start_lekiwi.sh'`
2. Laptop: `~/lekiwi_control/run.sh`, then open http://127.0.0.1:8000

Do not run another client (such as `teleop_full.py`) at the same time: they would split the robot's data.
STOP, Space, hiding the page or losing the connection stops the wheels. The arm stays powered and holds.
The arm goes limp when the host on the Orin exits.

## First time: calibrate the camera (needed for a good map and before the robot may drive itself)

Put the cube on the floor about 50 cm straight in front of the base camera, leave 40 cm free all round and 60 cm behind, click **Enable control**,
then **Calibrate the camera** > **Calibrate automatically** (under the map). The robot folds its arm, makes short moves and turns until the camera sees its first view again, whatever the wheels say.
The full turn gives the lens and the camera's tilt. The cube gives the distances; the scale comes from `height_m` in `config.json`
(7 cm, the designed height of the lens: change it if your camera sits elsewhere). The measured wheel errors
(`turn_scale`, `move_scale` in `camera_mount.json`) also correct the map. If the obstacle distances do not agree
with the cube, only the cube picker is unlocked. Repeat after moving or refocusing the base camera.
The pictures of the last run are kept in `calibration_shots.npz`; `selfcal.py calibration_shots.npz` calculates them again.

The base camera's gain is set to 50 for dim rooms by `start_lekiwi.sh` on the Orin (`FRONT_GAIN=0` restores the default).

## Navigation and following

Click the map to drive there. **Route planner**: A* and Dijkstra (same shortest safe route, searched differently), Theta* (straight lines at any angle),
RRT* (random tree). **Driving**: follow the route, or DWA, which tries many speeds and turns and steers around obstacles as the camera sees them.
Both apply to Explore too, and are remembered in `navigation.json`. Test: `tests/test_navigation.py`.

Follow keeps about 1 m away and backs off below 0.8 m. There is no camera at the back: it stops for obstacles the map knows,
and backs at most 0.5 m into places the map does not know.

## ROS 2 and Isaac Sim

`ros_port.py` gives the ROS 2 bridge in `~/lekiwi_isaac` the robot's data. ROS 2 may only move the robot after **Enable control** and then
**ROS 2 control** on the page. See `~/lekiwi_isaac/README.md`, section 5.

## Driving itself

- **Explore room**: looks around, visits every open edge of the map, returns to the start.
- **Click the map**: drives there around obstacles.
- **Follow person**: stays about 1 m from the nearest person, stops when they are out of view and looks around for them.
- **Pick up cube**: needs the four taught steps under the map. Saved in `cube.json`.
- **Collect sample**: 3 rounds of picking up the cube, driving 10 cm with it, putting it down and backing off 15 cm. Needs the cube in view and the taught steps. It freezes, arm included, while YOLO sees a person within 1.8 m, but YOLO can miss people, above all when only their legs are in view. Good rounds become a LeRobot dataset in `samples/lekiwi_DATE` (`samples.py`; both cameras, 10 pictures a second, LeKiwi's names and units). Read it with `video_backend="pyav"`. Test: `tests/sample_test.py /tmp/some_folder`.

It sees only what the base camera sees: nothing behind or beside it, and glass, thin legs, cables, stairs and drops may be missed.
Any drive key or slider takes over; STOP or Space stops. If the page closes the wheels stop.

## Files

- `config.json`: robot address, speed limits, YOLO settings, base camera position (measure `forward_m`; the distance check sets height and tilt).
- `calibrate_camera.py`: measures the base camera lens with a printed chessboard (9x6 inner corners). Focus the lens first.
- `vslam.py`: planar VSLAM (ORB landmarks, wheel odometry, depth, bundle adjustment, loop closing).
- `dense.py`: the 3D map (Map, 3D view). Depth Anything 3 Metric Large (`da3/`, Apache 2.0) gives each keyframe a depth picture, corrected with the floor (whose distance is known) and two factors measured on the real robot (`GAIN`, `NEAR_GAIN` in `dense.py`; measure them again if the camera moves), then fused (TSDF). Depth beyond 2.5 m, people and the gripper are left out. Needs a calibrated camera and about 1.3 GB of free graphics memory. **Save map** writes a coloured `.ply` for MeshLab, CloudCompare or Blender.
- `perception.py`: YOLO, cube finder, depth network corrected with the floor. `navigation.py`: obstacle map and routes. `autopilot.py`: the autonomous modes. `selfcal.py`: the automatic calibration. `lens.py`: the lens measurement by hand.
- `maps/`: saved maps (JSON and PLY).

Tests use a simulated robot, never the real one:
`python tests/test_control.py`, `python tests/slam_accuracy.py 0 circle 3`, `python tests/browser_test.py /tmp/some_folder`,
`python tests/test_floor.py`, `python tests/auto_test.py explore|goto|follow|pick|calibrate /tmp/some_folder 290`,
`python tests/test_autocal.py`, `python tests/test_autopilot.py`, `python tests/test_reconnect.py`
(Python: `~/miniconda3/envs/lerobot_yolo/bin/python`)
