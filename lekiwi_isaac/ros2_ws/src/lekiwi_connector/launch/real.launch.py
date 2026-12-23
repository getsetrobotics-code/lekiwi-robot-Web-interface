"""ros2 launch lekiwi_connector real.launch.py [rviz:=true]"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from lekiwi_connector.joints import CENTRE, GROUND


def generate_launch_description():
    folder = os.path.expanduser(os.environ.get("LEKIWI_URDF_DIR", "~/LeKiwi_src/URDF"))
    with open(os.path.join(folder, "LeKiwi.urdf")) as f:
        urdf = f.read().replace('filename="meshes/', f'filename="file://{folder}/meshes/')
    rviz = os.path.join(os.path.dirname(os.path.abspath(__file__)), "real.rviz")
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("port", default_value="5565"),
        Node(package="lekiwi_connector", executable="bridge", output="screen",
             parameters=[{"port": LaunchConfiguration("port")}]),
        Node(package="robot_state_publisher", executable="robot_state_publisher", namespace="lekiwi_real",
             parameters=[{"robot_description": urdf}]),
        # LeKiwi.urdf has its front along +y; base_link follows ROS: x forward, on the floor between the wheels
        Node(package="tf2_ros", executable="static_transform_publisher", namespace="lekiwi_real",
             arguments=["--x", str(-CENTRE[1]), "--y", str(CENTRE[0]), "--z", str(GROUND), "--yaw", "-1.5707963",
                        "--frame-id", "base_link", "--child-frame-id", "base_plate_layer1-v5"]),
        Node(package="rviz2", executable="rviz2", arguments=["-d", rviz], condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
