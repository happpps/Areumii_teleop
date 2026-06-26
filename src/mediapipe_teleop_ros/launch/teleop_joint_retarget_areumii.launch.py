#!/usr/bin/env python3
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    enable_shoulder = LaunchConfiguration("enable_shoulder")
    elbow_gain = LaunchConfiguration("elbow_gain")
    elbow_offset = LaunchConfiguration("elbow_offset")
    alpha = LaunchConfiguration("alpha")

    return LaunchDescription([
        DeclareLaunchArgument("enable_shoulder", default_value="false"),
        DeclareLaunchArgument("elbow_gain", default_value="1.0"),
        DeclareLaunchArgument("elbow_offset", default_value="0.0"),
        DeclareLaunchArgument("alpha", default_value="0.25"),

        Node(
            package="mediapipe_teleop_ros",
            executable="areumii_arm_retarget_node",
            name="areumii_arm_retarget_node",
            output="screen",
            parameters=[{
                "shoulder_topic": "/human/right_shoulder",
                "elbow_topic": "/human/right_elbow",
                "wrist_topic": "/human/right_wrist",
                "command_topic": "/areum2_arm_l_controller/joint_trajectory",

                # Start with elbow-only mapping. Turn shoulder on after elbow direction is verified.
                "enable_shoulder": enable_shoulder,

                "elbow_gain": elbow_gain,
                "elbow_offset": elbow_offset,
                "alpha": alpha,

                # Safe defaults. Tune in RViz.
                "shoulder_pitch_offset": 0.0,
                "shoulder_roll_offset": 0.0,
                "shoulder_yaw_offset": 0.0,
                "wrist_yaw_offset": 0.0,
                "wrist_pitch_offset": 0.0,
                "wrist_roll_offset": 0.0,

                "elbow_min": -1.5,
                "elbow_max": 1.5,
                "command_time": 0.08,
                "rate_hz": 30.0,
            }],
        ),
    ])
