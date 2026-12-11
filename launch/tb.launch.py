import os
from ament_index_python import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource
import logging


def generate_launch_description():
    # logging.root.gsetLevel(logging.DEBUG)  #

    nav2_parm_path = os.path.join(
        get_package_share_directory("control_tb"), "launch", "burger.yaml"
    )

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [
                os.path.join(
                    get_package_share_directory("turtlebot3_bringup"), "launch"
                ),
                "/robot.launch.py",
            ]
        ),
        launch_arguments=[("tb3_param_dir", nav2_parm_path)],
    )

    controller = Node(
        package="control_tb",
        executable="controller.py",
        name="controller",
        output="screen",
        parameters=[
            os.path.join(
                get_package_share_directory("control_tb"), "launch", "controller.yaml"
            ),
            {"use_sim_time": False},
        ],
    )

    return LaunchDescription(
        [
            gz_sim,
            controller,
        ]
    )
