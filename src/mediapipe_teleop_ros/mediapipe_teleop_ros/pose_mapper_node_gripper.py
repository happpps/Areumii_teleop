#!/usr/bin/env python3

import math
import numpy as np

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PointStamped, PoseStamped
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from tf2_ros import Buffer, TransformListener, LookupException, ConnectivityException, ExtrapolationException

class PoseMapperNode(Node):
    def __init__(self):
        super().__init__("pose_mapper_node")
        # ===== Parameters =====
        self.declare_parameter("wrist_topic", "/vision/right_wrist")
        self.declare_parameter("pose_command_topic", "/servo_node/pose_target_cmds")

        # Hand gesture -> gripper command
        # vision_node publishes "open" or "fist" on this topic.
        self.declare_parameter("hand_gesture_topic", "/human/right_hand_gesture")
        self.declare_parameter("gripper_command_topic", "/right_gripper_controller/joint_trajectory")
        self.declare_parameter("gripper_joint_name", "right_gripper_joint")
        self.declare_parameter("gripper_open_position", 0.04)
        self.declare_parameter("gripper_closed_position", 0.0)
        self.declare_parameter("gripper_move_time", 0.5)

        # Servo pose command frame
        # 실제 OpenArm base/world frame에 맞춰 수정 가능
        self.declare_parameter("command_frame", "base_link")

        # 현재 EE pose를 읽어올 frame
        # 실제 right arm tip link 이름으로 바꿔야 할 수 있음
        self.declare_parameter("ee_frame", "openarm_right_link7")

        # MediaPipe/Vision 좌표 변화량 → 로봇 이동량 스케일
        self.declare_parameter("scale_x", 0.35)
        self.declare_parameter("scale_y", 0.35)
        self.declare_parameter("scale_z", 0.30)

        # 한 callback당 최대 이동량 제한 [m]
        self.declare_parameter("max_step", 0.015)

        # 작업공간 제한 [m]
        self.declare_parameter("x_min", 0.10)
        self.declare_parameter("x_max", 0.60)
        self.declare_parameter("y_min", -0.50)
        self.declare_parameter("y_max", 0.20)
        self.declare_parameter("z_min", 0.05)
        self.declare_parameter("z_max", 0.65)

        self.wrist_topic = self.get_parameter("wrist_topic").value
        self.pose_command_topic = self.get_parameter("pose_command_topic").value
        self.hand_gesture_topic = self.get_parameter("hand_gesture_topic").value
        self.gripper_command_topic = self.get_parameter("gripper_command_topic").value
        self.gripper_joint_name = self.get_parameter("gripper_joint_name").value
        self.gripper_open_position = float(self.get_parameter("gripper_open_position").value)
        self.gripper_closed_position = float(self.get_parameter("gripper_closed_position").value)
        self.gripper_move_time = float(self.get_parameter("gripper_move_time").value)
        self.command_frame = self.get_parameter("command_frame").value
        self.ee_frame = self.get_parameter("ee_frame").value

        self.scale_x = float(self.get_parameter("scale_x").value)
        self.scale_y = float(self.get_parameter("scale_y").value)
        self.scale_z = float(self.get_parameter("scale_z").value)
        self.max_step = float(self.get_parameter("max_step").value)

        self.x_min = float(self.get_parameter("x_min").value)
        self.x_max = float(self.get_parameter("x_max").value)
        self.y_min = float(self.get_parameter("y_min").value)
        self.y_max = float(self.get_parameter("y_max").value)
        self.z_min = float(self.get_parameter("z_min").value)
        self.z_max = float(self.get_parameter("z_max").value)

        # ===== State =====
        self.human_origin = None
        self.robot_origin_pos = None
        self.robot_origin_ori = None
        self.target_pos = None
        self.current_gripper_gesture = None

        # ===== TF =====
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # ===== ROS I/O =====
        self.pose_pub = self.create_publisher(
            PoseStamped,
            self.pose_command_topic,
            10
        )

        self.gripper_pub = self.create_publisher(
            JointTrajectory,
            self.gripper_command_topic,
            10
        )

        self.wrist_sub = self.create_subscription(
            PointStamped,
            self.wrist_topic,
            self.wrist_callback,
            10
        )

        self.hand_gesture_sub = self.create_subscription(
            String,
            self.hand_gesture_topic,
            self.hand_gesture_callback,
            10
        )

        self.get_logger().info("vision_pose_mapper_node started")
        self.get_logger().info(f"Subscribe wrist: {self.wrist_topic}")
        self.get_logger().info(f"Publish pose: {self.pose_command_topic}")
        self.get_logger().info(f"Subscribe hand gesture: {self.hand_gesture_topic}")
        self.get_logger().info(f"Publish gripper: {self.gripper_command_topic} [{self.gripper_joint_name}]")
        self.get_logger().info(f"command_frame: {self.command_frame}, ee_frame: {self.ee_frame}")

        self.latest_elbow = None

        self.elbow_sub = self.create_subscription(
            PointStamped,
            "/human/right_elbow",
            self.elbow_callback,
            10
        )

    def clamp(self, value, low, high):
        return max(low, min(high, value))

    def clamp_workspace(self, pos):
        pos[0] = self.clamp(pos[0], self.x_min, self.x_max)
        pos[1] = self.clamp(pos[1], self.y_min, self.y_max)
        pos[2] = self.clamp(pos[2], self.z_min, self.z_max)
        return pos

    def limit_step(self, desired, current):
        delta = desired - current
        dist = np.linalg.norm(delta)

        if dist > self.max_step:
            delta = delta / dist * self.max_step

        return current + delta

    def get_current_ee_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.command_frame,
                self.ee_frame,
                rclpy.time.Time()
            )

            pos = np.array([
                tf.transform.translation.x,
                tf.transform.translation.y,
                tf.transform.translation.z,
            ], dtype=float)

            ori = tf.transform.rotation

            return pos, ori

        except (LookupException, ConnectivityException, ExtrapolationException) as e:
            self.get_logger().warn(
                f"TF lookup failed: {self.command_frame} -> {self.ee_frame}: {e}"
            )
            return None, None
        
    def quaternion_from_euler(self, roll, pitch, yaw):
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)

        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy
        qw = cr * cp * cy + sr * sp * sy

        return qx, qy, qz, qw
    

    def elbow_callback(self, msg):
        self.latest_elbow = np.array([
            msg.point.x,
            msg.point.y,
            msg.point.z,
        ], dtype=float)

    def publish_gripper_position(self, position):
        traj = JointTrajectory()
        traj.header.stamp = self.get_clock().now().to_msg()
        traj.joint_names = [str(self.gripper_joint_name)]

        point = JointTrajectoryPoint()
        point.positions = [float(position)]
        point.time_from_start.sec = int(self.gripper_move_time)
        point.time_from_start.nanosec = int((self.gripper_move_time % 1.0) * 1e9)
        traj.points.append(point)

        self.gripper_pub.publish(traj)

    def hand_gesture_callback(self, msg: String):
        gesture = msg.data.strip().lower()
        if gesture in ("fist", "close", "closed"):
            normalized_gesture = "fist"
            target_position = self.gripper_closed_position
        elif gesture in ("open", "opened"):
            normalized_gesture = "open"
            target_position = self.gripper_open_position
        else:
            self.get_logger().warn(f"Unknown hand gesture received: {msg.data}")
            return

        # Same gesture가 계속 들어와도 그리퍼 명령을 반복해서 보내지 않음.
        if normalized_gesture == self.current_gripper_gesture:
            return

        self.publish_gripper_position(target_position)
        self.current_gripper_gesture = normalized_gesture

        action = "close" if normalized_gesture == "fist" else "open"
        self.get_logger().info(
            f"Gesture={normalized_gesture} -> gripper {action} "
            f"({self.gripper_joint_name}={target_position:.3f})"
        )

    def wrist_callback(self, msg: PointStamped):
        # vision_node에서 받은 사람 손목 좌표
        # 보통 MediaPipe normalized coordinate이면 x,y는 0~1, z는 상대 깊이
        human_wrist = np.array([
            msg.point.x,
            msg.point.y,
            msg.point.z,
        ], dtype=float)

        # 최초 1회 기준점 설정
        if self.human_origin is None:
            robot_pos, robot_ori = self.get_current_ee_pose()

            if robot_pos is None:
                self.get_logger().warn("Cannot set origin because EE TF is not available yet.")
                return

            self.human_origin = human_wrist.copy()
            self.robot_origin_pos = robot_pos.copy()
            self.robot_origin_ori = robot_ori
            self.target_pos = robot_pos.copy()

            self.get_logger().info(f"Human origin set: {self.human_origin}")
            self.get_logger().info(f"Robot origin set: {self.robot_origin_pos}")
            return

        # 사람 손목의 상대 이동량
        human_delta = human_wrist - self.human_origin

        # ===== 좌표 매핑 =====
        # 여기 튜닝이 제일 중요함.
        #
        # vision x: 화면 오른쪽 증가
        # vision y: 화면 아래쪽 증가
        # vision z: 카메라 기준 상대 깊이
        #
        # 아래 매핑은 예시:
        # 손을 카메라 쪽/앞뒤로 움직임 -> robot x
        # 손을 좌우로 움직임 -> robot y
        # 손을 위아래로 움직임 -> robot z
        desired = self.robot_origin_pos.copy()

        desired[0] = self.robot_origin_pos[0] + self.scale_z * (-human_delta[2])
        desired[1] = self.robot_origin_pos[1] + self.scale_x * (human_delta[0])
        desired[2] = self.robot_origin_pos[2] + self.scale_y * (-human_delta[1])

        desired = self.clamp_workspace(desired)
        self.target_pos = self.limit_step(desired, self.target_pos)

        # ===== PoseStamped 생성 =====
        pose_msg = PoseStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = self.command_frame

        pose_msg.pose.position.x = float(self.target_pos[0])
        pose_msg.pose.position.y = float(self.target_pos[1])
        pose_msg.pose.position.z = float(self.target_pos[2])

        # orientation

        if self.latest_elbow is not None:
            forearm = human_wrist - self.latest_elbow
            norm = np.linalg.norm(forearm)

            if norm > 1e-6:
                forearm = forearm / norm

                yaw = math.atan2(forearm[1], forearm[0])
                pitch = math.atan2(
                    -forearm[2],
                    math.sqrt(forearm[0] ** 2 + forearm[1] ** 2)
                )

                # roll은 MediaPipe Pose만으로는 부정확하므로 일단 0
                roll = 0.0

                qx, qy, qz, qw = self.quaternion_from_euler(roll, pitch, yaw)

                pose_msg.pose.orientation.x = qx
                pose_msg.pose.orientation.y = qy
                pose_msg.pose.orientation.z = qz
                pose_msg.pose.orientation.w = qw
            else:
                pose_msg.pose.orientation = self.robot_origin_ori
        else:
            pose_msg.pose.orientation = self.robot_origin_ori

        self.pose_pub.publish(pose_msg)

        self.get_logger().info(
            f"target pose: x={self.target_pos[0]:.3f}, "
            f"y={self.target_pos[1]:.3f}, "
            f"z={self.target_pos[2]:.3f}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = PoseMapperNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()