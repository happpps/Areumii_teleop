#!/usr/bin/env python3
import math

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from geometry_msgs.msg import PointStamped, PoseStamped
from std_msgs.msg import String
from control_msgs.action import GripperCommand


class MapperNode(Node):
    """
    Convert human wrist motion to OpenArm EE delta command, and hand gesture to GripperCommand action.

    Inputs:
      /human/right_wrist        : geometry_msgs/PointStamped
      /human/right_hand_gesture : std_msgs/String, expected: "open" or "fist"

    Outputs:
      /teleop/right_arm/delta_ee                    : geometry_msgs/PoseStamped
      /right_gripper_controller/gripper_cmd action  : control_msgs/action/GripperCommand

    Arm output is NOT an absolute target pose. pose.position.x/y/z are velocity-like delta commands.
    moveit_target_openarm.py converts this PoseStamped delta to TwistStamped for MoveIt Servo.
    """

    def __init__(self):
        super().__init__("mapper_node")

        # ===== Arm mapping parameters =====
        self.declare_parameter("input_topic", "/human/right_wrist")
        self.declare_parameter("output_topic", "/teleop/right_arm/delta_ee")
        self.declare_parameter("frame_id", "base_link")
        self.declare_parameter("scale", 1.0)
        self.declare_parameter("deadband", 0.01)
        self.declare_parameter("max_cmd", 0.20)
        self.declare_parameter("invert_x", False)
        self.declare_parameter("invert_y", False)
        self.declare_parameter("invert_z", True)

        # ===== Gripper gesture/action parameters =====
        self.declare_parameter("enable_gripper", True)
        self.declare_parameter("hand_gesture_topic", "/human/right_hand_gesture")
        self.declare_parameter("gripper_action_name", "/right_gripper_controller/gripper_cmd")
        self.declare_parameter("gripper_open_position", 0.044)
        self.declare_parameter("gripper_closed_position", 0.0)
        self.declare_parameter("gripper_max_effort", 10.0)
        self.declare_parameter("republish_same_gesture", False)
        self.declare_parameter("gesture_confirm_frames", 1)
        self.declare_parameter("wait_for_action_server_sec", 2.0)
        self.declare_parameter("test_gripper_on_start", False)

        self.input_topic = str(self.get_parameter("input_topic").value)
        self.output_topic = str(self.get_parameter("output_topic").value)
        self.frame_id = str(self.get_parameter("frame_id").value)
        self.scale = float(self.get_parameter("scale").value)
        self.deadband = float(self.get_parameter("deadband").value)
        self.max_cmd = float(self.get_parameter("max_cmd").value)
        self.invert_x = bool(self.get_parameter("invert_x").value)
        self.invert_y = bool(self.get_parameter("invert_y").value)
        self.invert_z = bool(self.get_parameter("invert_z").value)

        self.enable_gripper = bool(self.get_parameter("enable_gripper").value)
        self.hand_gesture_topic = str(self.get_parameter("hand_gesture_topic").value)
        self.gripper_action_name = str(self.get_parameter("gripper_action_name").value)
        self.gripper_open_position = float(self.get_parameter("gripper_open_position").value)
        self.gripper_closed_position = float(self.get_parameter("gripper_closed_position").value)
        self.gripper_max_effort = float(self.get_parameter("gripper_max_effort").value)
        self.republish_same_gesture = bool(self.get_parameter("republish_same_gesture").value)
        self.gesture_confirm_frames = max(1, int(self.get_parameter("gesture_confirm_frames").value))
        self.wait_for_action_server_sec = float(self.get_parameter("wait_for_action_server_sec").value)
        self.test_gripper_on_start = bool(self.get_parameter("test_gripper_on_start").value)

        self.sub = self.create_subscription(PointStamped, self.input_topic, self.cb_wrist, 10)
        self.pub = self.create_publisher(PoseStamped, self.output_topic, 10)

        self.gripper_client = None
        self.gesture_sub = None
        if self.enable_gripper:
            self.gesture_sub = self.create_subscription(String, self.hand_gesture_topic, self.cb_hand_gesture, 10)
            self.gripper_client = ActionClient(self, GripperCommand, self.gripper_action_name)

        self.prev = None
        self.pending_gesture = None
        self.pending_count = 0
        self.last_commanded_gesture = None
        self._startup_test_sent = False

        if self.enable_gripper and self.test_gripper_on_start:
            self.create_timer(2.0, self._send_startup_test_once)

        self.get_logger().info(f"Arm input      : {self.input_topic}")
        self.get_logger().info(f"Arm output     : {self.output_topic}")
        self.get_logger().info(f"Arm frame      : {self.frame_id}")
        if self.enable_gripper:
            self.get_logger().info(f"Gesture input  : {self.hand_gesture_topic}")
            self.get_logger().info(f"Gripper action : {self.gripper_action_name}")
            self.get_logger().info(
                f"Gripper pos    : open={self.gripper_open_position}, closed={self.gripper_closed_position}, "
                f"effort={self.gripper_max_effort}"
            )

    def _send_startup_test_once(self):
        if self._startup_test_sent:
            return
        self._startup_test_sent = True
        self.send_gripper_goal(self.gripper_open_position, "startup-open-test")

    def apply_deadband(self, v: float) -> float:
        return 0.0 if abs(v) < self.deadband else v

    def clamp(self, v: float) -> float:
        return max(min(v, self.max_cmd), -self.max_cmd)

    @staticmethod
    def sign(invert: bool) -> float:
        return -1.0 if invert else 1.0

    def cb_wrist(self, msg: PointStamped):
        p = msg.point

        if self.prev is None:
            self.prev = (p.x, p.y, p.z)
            self.get_logger().info("Previous wrist position initialized")
            return

        dx = self.apply_deadband(p.x - self.prev[0])
        dy = self.apply_deadband(p.y - self.prev[1])
        dz = self.apply_deadband(p.z - self.prev[2])
        self.prev = (p.x, p.y, p.z)

        cmd_x = self.clamp(self.sign(self.invert_x) * self.scale * dz)
        cmd_y = self.clamp(self.sign(self.invert_y) * self.scale * dx)
        cmd_z = self.clamp(self.sign(self.invert_z) * self.scale * dy)

        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = self.frame_id
        pose.pose.position.x = cmd_x
        pose.pose.position.y = cmd_y
        pose.pose.position.z = cmd_z
        pose.pose.orientation.x = 0.0
        pose.pose.orientation.y = 0.0
        pose.pose.orientation.z = 0.0
        pose.pose.orientation.w = 1.0
        self.pub.publish(pose)

    def normalize_gesture(self, gesture: str):
        g = gesture.strip().lower()
        if g in ("fist", "close", "closed", "grasp", "grab"):
            return "fist"
        if g in ("open", "opened", "release"):
            return "open"
        return None

    def cb_hand_gesture(self, msg: String):
        gesture = self.normalize_gesture(msg.data)
        if gesture is None:
            self.get_logger().warn(f"Unknown hand gesture: {msg.data}")
            return

        if gesture == self.pending_gesture:
            self.pending_count += 1
        else:
            self.pending_gesture = gesture
            self.pending_count = 1

        if self.pending_count < self.gesture_confirm_frames:
            return

        if (not self.republish_same_gesture) and gesture == self.last_commanded_gesture:
            return

        if gesture == "fist":
            self.send_gripper_goal(self.gripper_closed_position, "close")
        elif gesture == "open":
            self.send_gripper_goal(self.gripper_open_position, "open")

        self.last_commanded_gesture = gesture

    def send_gripper_goal(self, position: float, label: str):
        if self.gripper_client is None:
            return

        if not self.gripper_client.wait_for_server(timeout_sec=self.wait_for_action_server_sec):
            self.get_logger().warn(
                f"Gripper action server not available: {self.gripper_action_name}. "
                "Check right_gripper_controller state/action name."
            )
            return

        goal = GripperCommand.Goal()
        goal.command.position = float(position)
        goal.command.max_effort = float(self.gripper_max_effort)

        self.get_logger().info(
            f"Sending gripper {label}: position={goal.command.position:.4f}, "
            f"max_effort={goal.command.max_effort:.2f}"
        )
        future = self.gripper_client.send_goal_async(goal)
        future.add_done_callback(lambda f: self._goal_response_callback(f, label))

    def _goal_response_callback(self, future, label: str):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warn(f"Gripper {label} goal rejected")
            return
        self.get_logger().info(f"Gripper {label} goal accepted")
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(lambda f: self._goal_result_callback(f, label))

    def _goal_result_callback(self, future, label: str):
        result = future.result().result
        self.get_logger().info(
            f"Gripper {label} result: position={result.position:.4f}, "
            f"reached={result.reached_goal}, stalled={result.stalled}"
        )


def main():
    rclpy.init()
    node = MapperNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()