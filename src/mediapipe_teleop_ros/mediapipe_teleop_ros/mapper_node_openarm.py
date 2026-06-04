#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped, PoseStamped


class MapperNode(Node):
    """
    Convert human wrist motion to OpenArm EE delta command.

    Input:
      /human/right_wrist : geometry_msgs/PointStamped

    Output:
      /teleop/right_arm/delta_ee : geometry_msgs/PoseStamped

    Note:
      This does NOT publish an absolute target pose.
      pose.position.x/y/z are used as velocity-like delta commands for MoveIt Servo.
    """

    def __init__(self):
        super().__init__("mapper_node")

        # OpenArm right-arm defaults.
        # Override with launch parameters if you use left_arm or a different base/planning frame.
        self.declare_parameter("input_topic", "/human/right_wrist")
        self.declare_parameter("output_topic", "/teleop/right_arm/delta_ee")
        self.declare_parameter("frame_id", "base_link")

        # Human wrist delta -> robot EE command scale.
        # MediaPipe coordinates can be noisy, so keep this conservative at first.
        self.declare_parameter("scale", 1.0)

        # Deadband to reduce jitter from MediaPipe.
        # If your input is in meters, 0.005~0.02 is usually more reasonable than 0.5.
        # If your input is pixel-like, increase this value.
        self.declare_parameter("deadband", 0.01)

        # Clamp for safety. These values are interpreted as twist-like commands later.
        self.declare_parameter("max_cmd", 0.20)

        # Axis mapping and sign parameters.
        # Default mapping:
        #   human dz -> robot x
        #   human dx -> robot y
        #   human dy -> robot z, inverted
        self.declare_parameter("invert_x", False)
        self.declare_parameter("invert_y", False)
        self.declare_parameter("invert_z", True)

        self.input_topic = str(self.get_parameter("input_topic").value)
        self.output_topic = str(self.get_parameter("output_topic").value)
        self.frame_id = str(self.get_parameter("frame_id").value)
        self.scale = float(self.get_parameter("scale").value)
        self.deadband = float(self.get_parameter("deadband").value)
        self.max_cmd = float(self.get_parameter("max_cmd").value)

        self.invert_x = bool(self.get_parameter("invert_x").value)
        self.invert_y = bool(self.get_parameter("invert_y").value)
        self.invert_z = bool(self.get_parameter("invert_z").value)

        self.sub = self.create_subscription(
            PointStamped, self.input_topic, self.cb_wrist, 10
        )

        self.pub = self.create_publisher(
            PoseStamped, self.output_topic, 10
        )

        self.prev = None

        self.get_logger().info(f"Subscribing: {self.input_topic}")
        self.get_logger().info(f"Publishing : {self.output_topic}")
        self.get_logger().info(f"Frame      : {self.frame_id}")

    def apply_deadband(self, v: float) -> float:
        if abs(v) < self.deadband:
            return 0.0
        return v

    def clamp(self, v: float) -> float:
        return max(min(v, self.max_cmd), -self.max_cmd)

    @staticmethod
    def sign(invert: bool) -> float:
        return -1.0 if invert else 1.0

    def cb_wrist(self, msg: PointStamped):
        p = msg.point

        # Delta from previous wrist position.
        if self.prev is None:
            self.prev = (p.x, p.y, p.z)
            self.get_logger().info("Previous wrist position initialized")
            return

        dx = p.x - self.prev[0]
        dy = p.y - self.prev[1]
        dz = p.z - self.prev[2]

        self.prev = (p.x, p.y, p.z)

        dx = self.apply_deadband(dx)
        dy = self.apply_deadband(dy)
        dz = self.apply_deadband(dz)

        # Coordinate mapping for OpenArm Servo command frame.
        # Human wrist forward/back depth dz -> OpenArm +x
        # Human wrist left/right dx       -> OpenArm +y
        # Human wrist up/down dy          -> OpenArm +z, sign configurable
        cmd_x = self.clamp(self.sign(self.invert_x) * self.scale * dz)
        cmd_y = self.clamp(self.sign(self.invert_y) * self.scale * dx)
        cmd_z = self.clamp(self.sign(self.invert_z) * self.scale * dy)

        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = self.frame_id

        # These are delta / velocity-like commands, not an absolute target pose.
        pose.pose.position.x = cmd_x
        pose.pose.position.y = cmd_y
        pose.pose.position.z = cmd_z

        # Angular command is unused for now.
        pose.pose.orientation.x = 0.0
        pose.pose.orientation.y = 0.0
        pose.pose.orientation.z = 0.0
        pose.pose.orientation.w = 1.0

        self.pub.publish(pose)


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
