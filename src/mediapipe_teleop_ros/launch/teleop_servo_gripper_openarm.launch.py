#!/usr/bin/env python3
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    scale = LaunchConfiguration("scale")
    deadband = LaunchConfiguration("deadband")
    max_cmd = LaunchConfiguration("max_cmd")

    command_frame = LaunchConfiguration("command_frame")
    max_linear = LaunchConfiguration("max_linear")
    max_angular = LaunchConfiguration("max_angular")

    return LaunchDescription([

        DeclareLaunchArgument("scale", default_value="0.5"),
        DeclareLaunchArgument("deadband", default_value="0.0005"),
        DeclareLaunchArgument("max_cmd", default_value="1.10"),

        DeclareLaunchArgument("command_frame", default_value="base_link"),
        DeclareLaunchArgument("max_linear", default_value="0.20"),
        DeclareLaunchArgument("max_angular", default_value="0.30"),


        # Modified mapper: /human/right_wrist -> /teleop/delta_ee
        Node(
            package="mediapipe_teleop_ros",
            executable="mapper_node_openarm_gripper",
            name="mapper_node_openarm_gripper",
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
            executable="moveit_target_openarm",
            name="moveit_target_openarm",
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
