#!/usr/bin/env python3
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    camera_index = LaunchConfiguration("camera_index")
    model_path = LaunchConfiguration("model_path")
    show_window = LaunchConfiguration("show_window")
    mirror_view = LaunchConfiguration("mirror_view")

    scale = LaunchConfiguration("scale")
    deadband = LaunchConfiguration("deadband")
    max_cmd = LaunchConfiguration("max_cmd")

    command_frame = LaunchConfiguration("command_frame")
    max_linear = LaunchConfiguration("max_linear")
    max_angular = LaunchConfiguration("max_angular")

    return LaunchDescription([
        DeclareLaunchArgument("camera_index", default_value="0"),
        DeclareLaunchArgument("model_path", default_value="pose_landmarker_full.task"),
        DeclareLaunchArgument("show_window", default_value="true"),
        DeclareLaunchArgument("mirror_view", default_value="true"),

        DeclareLaunchArgument("scale", default_value="15.0"),
        DeclareLaunchArgument("deadband", default_value="0.005"),
        DeclareLaunchArgument("max_cmd", default_value="0.10"),

        DeclareLaunchArgument("command_frame", default_value="panda_link0"),
        DeclareLaunchArgument("max_linear", default_value="0.20"),
        DeclareLaunchArgument("max_angular", default_value="0.50"),

        # Existing vision node: unchanged behavior.
        # Node(
        #     package="mediapipe_teleop_ros",
        #     executable="vision_node",
        #     name="vision_node",
        #     output="screen",
        #     parameters=[{
        #         "camera_index": camera_index,
        #         "model_path": model_path,
        #         "show_window": show_window,
        #         "mirror_view": mirror_view,
        #     }],
        # ),

        # Modified mapper: /human/right_wrist -> /teleop/delta_ee
        Node(
            package="mediapipe_teleop_ros",
            executable="mapper_node",
            name="mapper_node",
            output="screen",
            parameters=[{
                "input_topic": "/human/right_wrist",
                "output_topic": "/teleop/delta_ee",
                "frame_id": command_frame,
                "scale": scale,
                "deadband": deadband,
                "max_cmd": max_cmd,
            }],
        ),

        # Modified moveit_target: /teleop/delta_ee -> /servo_node/delta_twist_cmds
        Node(
            package="mediapipe_teleop_ros",
            executable="moveit_target",
            name="moveit_target",
            output="screen",
            parameters=[{
                "input_topic": "/teleop/delta_ee",
                "servo_twist_topic": "/servo_node/delta_twist_cmds",
                "command_frame": command_frame,
                "max_linear": max_linear,
                "max_angular": max_angular,
            }],
        ),
    ])
