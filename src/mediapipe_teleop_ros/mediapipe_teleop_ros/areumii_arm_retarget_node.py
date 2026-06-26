#!/usr/bin/env python3
import math
import numpy as np

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PointStamped
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


class AreumiiArmRetargetNode(Node):
    """
    MediaPipe shoulder/elbow/wrist points -> Areumii arm JointTrajectory.

    Input topics:
      /human/right_shoulder : geometry_msgs/PointStamped
      /human/right_elbow    : geometry_msgs/PointStamped
      /human/right_wrist    : geometry_msgs/PointStamped

    Output topic:
      /areum2_arm_l_controller/joint_trajectory : trajectory_msgs/JointTrajectory
    """

    def __init__(self):
        super().__init__("areumii_arm_retarget_node")

        self.declare_parameter("shoulder_topic", "/human/right_shoulder")
        self.declare_parameter("elbow_topic", "/human/right_elbow")
        self.declare_parameter("wrist_topic", "/human/right_wrist")
        self.declare_parameter("command_topic", "/areum2_arm_l_controller/joint_trajectory")

        self.declare_parameter("rate_hz", 30.0)
        self.declare_parameter("command_time", 0.08)

        self.declare_parameter("enable_shoulder", False)
        self.declare_parameter("enable_wrist", False)

        self.declare_parameter("shoulder_pitch_offset", 0.0)
        self.declare_parameter("shoulder_roll_offset", 0.0)
        self.declare_parameter("shoulder_yaw_offset", 0.0)
        self.declare_parameter("elbow_offset", 0.0)
        self.declare_parameter("wrist_yaw_offset", 0.0)
        self.declare_parameter("wrist_pitch_offset", 0.0)
        self.declare_parameter("wrist_roll_offset", 0.0)

        self.declare_parameter("shoulder_pitch_gain", 0.6)
        self.declare_parameter("shoulder_roll_gain", 0.6)
        self.declare_parameter("shoulder_yaw_gain", 0.6)
        self.declare_parameter("elbow_gain", 1.0)

        self.declare_parameter("shoulder_pitch_min", -1.2)
        self.declare_parameter("shoulder_pitch_max", 1.2)
        self.declare_parameter("shoulder_roll_min", -1.2)
        self.declare_parameter("shoulder_roll_max", 1.2)
        self.declare_parameter("shoulder_yaw_min", -1.2)
        self.declare_parameter("shoulder_yaw_max", 1.2)
        self.declare_parameter("elbow_min", -1.5)
        self.declare_parameter("elbow_max", 1.5)

        self.declare_parameter("alpha", 0.25)

        self.shoulder_topic = self.get_parameter("shoulder_topic").value
        self.elbow_topic = self.get_parameter("elbow_topic").value
        self.wrist_topic = self.get_parameter("wrist_topic").value
        self.command_topic = self.get_parameter("command_topic").value
        self.command_time = float(self.get_parameter("command_time").value)
        self.alpha = float(self.get_parameter("alpha").value)

        self.joint_names = [
            "shoulder_pitch_joint",
            "shoulder_roll_joint",
            "shoulder_yaw_joint",
            "elbow_joint",
            "wrist_yaw_joint",
            "wrist_pitch_joint",
            "wrist_roll_joint",
        ]

        self.shoulder = None
        self.elbow = None
        self.wrist = None
        self.filtered_positions = None

        self.create_subscription(PointStamped, self.shoulder_topic, self.cb_shoulder, 10)
        self.create_subscription(PointStamped, self.elbow_topic, self.cb_elbow, 10)
        self.create_subscription(PointStamped, self.wrist_topic, self.cb_wrist, 10)

        self.pub = self.create_publisher(JointTrajectory, self.command_topic, 10)

        rate_hz = float(self.get_parameter("rate_hz").value)
        self.timer = self.create_timer(1.0 / rate_hz, self.tick)

        self.get_logger().info("Areumii retarget node started")
        self.get_logger().info(f"Sub shoulder: {self.shoulder_topic}")
        self.get_logger().info(f"Sub elbow   : {self.elbow_topic}")
        self.get_logger().info(f"Sub wrist   : {self.wrist_topic}")
        self.get_logger().info(f"Pub command : {self.command_topic}")

    @staticmethod
    def p_to_np(msg: PointStamped) -> np.ndarray:
        return np.array([msg.point.x, msg.point.y, msg.point.z], dtype=float)

    @staticmethod
    def clamp(v: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, v))

    @staticmethod
    def angle_between(a: np.ndarray, b: np.ndarray) -> float:
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na < 1e-8 or nb < 1e-8:
            return 0.0
        c = float(np.dot(a, b) / (na * nb))
        c = max(-1.0, min(1.0, c))
        return math.acos(c)

    def cb_shoulder(self, msg: PointStamped):
        self.shoulder = self.p_to_np(msg)

    def cb_elbow(self, msg: PointStamped):
        self.elbow = self.p_to_np(msg)

    def cb_wrist(self, msg: PointStamped):
        self.wrist = self.p_to_np(msg)

    def param(self, name: str) -> float:
        return float(self.get_parameter(name).value)

    def compute_targets(self):
        s = self.shoulder
        e = self.elbow
        w = self.wrist

        upper = e - s
        fore = w - e

        if np.linalg.norm(upper) < 1e-6 or np.linalg.norm(fore) < 1e-6:
            return None

        # Elbow flexion:
        # Straight arm -> elbow_angle ~= pi -> flex ~= 0.
        elbow_angle = self.angle_between(s - e, w - e)
        elbow_flex = math.pi - elbow_angle

        elbow = self.param("elbow_offset") + self.param("elbow_gain") * elbow_flex
        elbow = self.clamp(elbow, self.param("elbow_min"), self.param("elbow_max"))

        shoulder_pitch = self.param("shoulder_pitch_offset")
        shoulder_roll = self.param("shoulder_roll_offset")
        shoulder_yaw = self.param("shoulder_yaw_offset")

        if bool(self.get_parameter("enable_shoulder").value):
            ux, uy, uz = upper / (np.linalg.norm(upper) + 1e-8)

            # Initial guesses only. Tune signs/gains with RViz.
            shoulder_pitch += self.param("shoulder_pitch_gain") * math.atan2(
                -uy, math.sqrt(ux * ux + uz * uz)
            )
            shoulder_roll += self.param("shoulder_roll_gain") * math.atan2(
                ux, math.sqrt(uy * uy + uz * uz)
            )
            shoulder_yaw += self.param("shoulder_yaw_gain") * math.atan2(
                uz, math.sqrt(ux * ux + uy * uy)
            )

            shoulder_pitch = self.clamp(
                shoulder_pitch, self.param("shoulder_pitch_min"), self.param("shoulder_pitch_max")
            )
            shoulder_roll = self.clamp(
                shoulder_roll, self.param("shoulder_roll_min"), self.param("shoulder_roll_max")
            )
            shoulder_yaw = self.clamp(
                shoulder_yaw, self.param("shoulder_yaw_min"), self.param("shoulder_yaw_max")
            )

        wrist_yaw = self.param("wrist_yaw_offset")
        wrist_pitch = self.param("wrist_pitch_offset")
        wrist_roll = self.param("wrist_roll_offset")

        return np.array([
            shoulder_pitch,
            shoulder_roll,
            shoulder_yaw,
            elbow,
            wrist_yaw,
            wrist_pitch,
            wrist_roll,
        ], dtype=float)

    def tick(self):
        if self.shoulder is None or self.elbow is None or self.wrist is None:
            return

        target = self.compute_targets()
        if target is None:
            return

        if self.filtered_positions is None:
            self.filtered_positions = target
        else:
            a = max(0.0, min(1.0, self.alpha))
            self.filtered_positions = (1.0 - a) * self.filtered_positions + a * target

        traj = JointTrajectory()
        traj.header.stamp = self.get_clock().now().to_msg()
        traj.joint_names = self.joint_names

        pt = JointTrajectoryPoint()
        pt.positions = [float(x) for x in self.filtered_positions]
        pt.time_from_start.sec = int(self.command_time)
        pt.time_from_start.nanosec = int((self.command_time - int(self.command_time)) * 1e9)

        traj.points.append(pt)
        self.pub.publish(traj)


def main():
    rclpy.init()
    node = AreumiiArmRetargetNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
