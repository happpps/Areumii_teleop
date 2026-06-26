#!/usr/bin/env python3
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # Human wrist delta -> robot command scaling
    scale = LaunchConfiguration("scale")
    deadband = LaunchConfiguration("deadband")
    max_cmd = LaunchConfiguration("max_cmd")

    # MoveIt Servo command settings
    command_frame = LaunchConfiguration("command_frame")
    max_linear = LaunchConfiguration("max_linear")
    max_angular = LaunchConfiguration("max_angular")

    # Topics
    input_topic = LaunchConfiguration("input_topic")
    delta_topic = LaunchConfiguration("delta_topic")
    servo_twist_topic = LaunchConfiguration("servo_twist_topic")

    return LaunchDescription([
        # Areumii/Areum2 first-test defaults.
        # Adjust command_frame after checking the actual base/planning frame:
        #   grep "<link name" /tmp/arum2.urdf | head
        DeclareLaunchArgument("command_frame", default_value="base_link"),

        # Conservative values for first tests.
        DeclareLaunchArgument("scale", default_value="0.5"),
        DeclareLaunchArgument("deadband", default_value="0.0005"),
        DeclareLaunchArgument("max_cmd", default_value="1.10"),
        DeclareLaunchArgument("max_linear", default_value="0.10"),
        DeclareLaunchArgument("max_angular", default_value="0.30"),

        # Topic defaults.
        DeclareLaunchArgument("input_topic", default_value="/human/right_wrist"),
        DeclareLaunchArgument("delta_topic", default_value="/teleop/areumii/delta_ee"),
        DeclareLaunchArgument("servo_twist_topic", default_value="/servo_node/delta_twist_cmds"),

        # Mapper:
        # /human/right_wrist -> /teleop/areumii/delta_ee
        #
        # This still uses mapper_node_openarm executable because the node logic is generic:
        # it maps human wrist delta to EE delta command.
        Node(
            package="mediapipe_teleop_ros",
            executable="mapper_node_openarm",
            name="mapper_node_areumii",
            output="screen",
            parameters=[{
                "input_topic": input_topic,
                "output_topic": delta_topic,
                "frame_id": command_frame,
                "scale": scale,
                "deadband": deadband,
                "max_cmd": max_cmd,

                # Axis sign tuning.
                # Change these if robot moves opposite to your hand.
                "invert_x": False,
                "invert_y": False,
                "invert_z": True,
            }],
        ),

        # MoveIt target bridge:
        # /teleop/areumii/delta_ee -> /servo_node/delta_twist_cmds
        #
        # This still uses moveit_target_openarm executable because it only converts
        # PoseStamped delta command into TwistStamped Servo command.
        Node(
            package="mediapipe_teleop_ros",
            executable="moveit_target_openarm",
            name="moveit_target_areumii",
            output="screen",
            parameters=[{
                "input_topic": delta_topic,
                "servo_twist_topic": servo_twist_topic,
                "command_frame": command_frame,
                "max_linear": max_linear,
                "max_angular": max_angular,
            }],
        ),
    ])
