# Capstone Teleoperation ROS2

This repository contains ROS2 packages for MediaPipe-based teleoperation using MoveIt Servo.

## Packages

- `mediapipe_teleop_ros`: MediaPipe vision node and teleoperation mapping nodes
- `openarm_servo_config`: MoveIt Servo launch and parameter files
- `ws_arum2_ros2`: robot URDF and MoveIt configuration for the Areum2 robot

## Main Pipeline

MediaPipe wrist tracking  
→ mapper node  
→ MoveIt Servo command  
→ ros2_control joint trajectory controller

## Build

```bash
cd ~/capdi_teleop_openarm
colcon build --symlink-install
source install/setup.bash
