#!/usr/bin/env python3
import math
import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped, TwistStamped


class MoveItTarget(Node):
    """
    Convert OpenArm EE delta command to MoveIt Servo TwistStamped command.

    Input:
      /teleop/right_arm/delta_ee : geometry_msgs/PoseStamped

    Output:
      /servo_node/delta_twist_cmds : geometry_msgs/TwistStamped

    This node sends velocity-like TwistStamped commands to MoveIt Servo.
    """

    def __init__(self):
        super().__init__("moveit_target")

        # OpenArm right-arm defaults.
        # If Servo uses a different planning frame, override command_frame in launch.
        self.declare_parameter("input_topic", "/teleop/right_arm/delta_ee")
        self.declare_parameter("servo_twist_topic", "/servo_node/delta_twist_cmds")
        self.declare_parameter("command_frame", "base_link")

        self.declare_parameter("linear_scale", 1.0)
        self.declare_parameter("angular_scale", 1.0)

        # Conservative limits for first OpenArm Servo tests.
        self.declare_parameter("max_linear", 0.10)
        self.declare_parameter("max_angular", 0.30)

        self.input_topic = str(self.get_parameter("input_topic").value)
        self.servo_twist_topic = str(self.get_parameter("servo_twist_topic").value)
        self.command_frame = str(self.get_parameter("command_frame").value)

        self.linear_scale = float(self.get_parameter("linear_scale").value)
        self.angular_scale = float(self.get_parameter("angular_scale").value)
        self.max_linear = float(self.get_parameter("max_linear").value)
        self.max_angular = float(self.get_parameter("max_angular").value)

        self.sub = self.create_subscription(
            PoseStamped, self.input_topic, self.cb_delta_ee, 10
        )

        self.pub = self.create_publisher(
            TwistStamped, self.servo_twist_topic, 10
        )

        self.get_logger().info(f"Subscribing  : {self.input_topic}")
        self.get_logger().info(f"Publishing   : {self.servo_twist_topic}")
        self.get_logger().info(f"Command frame: {self.command_frame}")

    @staticmethod
    def clamp(v: float, limit: float) -> float:
        if limit <= 0.0:
            return v
        return max(min(v, limit), -limit)

    def cb_delta_ee(self, msg: PoseStamped):
        twist = TwistStamped()
        twist.header.stamp = self.get_clock().now().to_msg()

        # MoveIt Servo will transform this frame to the active group's IK base frame
        # when TF is available. For the current OpenArm launch, base_link is the default.
        twist.header.frame_id = self.command_frame

        twist.twist.linear.x = self.clamp(
            msg.pose.position.x * self.linear_scale, self.max_linear
        )
        twist.twist.linear.y = self.clamp(
            msg.pose.position.y * self.linear_scale, self.max_linear
        )
        twist.twist.linear.z = self.clamp(
            msg.pose.position.z * self.linear_scale, self.max_linear
        )

        # Optional angular command.
        # Not quaternion tracking. orientation.x/y/z are interpreted as angular commands.
        twist.twist.angular.x = self.clamp(
            msg.pose.orientation.x * self.angular_scale, self.max_angular
        )
        twist.twist.angular.y = self.clamp(
            msg.pose.orientation.y * self.angular_scale, self.max_angular
        )
        twist.twist.angular.z = self.clamp(
            msg.pose.orientation.z * self.angular_scale, self.max_angular
        )

        vals = [
            twist.twist.linear.x,
            twist.twist.linear.y,
            twist.twist.linear.z,
            twist.twist.angular.x,
            twist.twist.angular.y,
            twist.twist.angular.z,
        ]

        if not all(math.isfinite(v) for v in vals):
            self.get_logger().warn("Invalid delta command received. Skipping.")
            return

        self.pub.publish(twist)


def main():
    rclpy.init()
    node = MoveItTarget()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
