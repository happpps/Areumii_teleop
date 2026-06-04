#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped, PoseStamped


class MapperNode(Node):
    """
    Convert human wrist motion to EE delta command.

    Input:
      /human/right_wrist : geometry_msgs/PointStamped

    Output:
      /teleop/delta_ee : geometry_msgs/PoseStamped

    Note:
      This does NOT publish an absolute target pose.
      pose.position.x/y/z are used as velocity-like delta commands for MoveIt Servo.
    """

    def __init__(self):
        super().__init__('mapper_node')

        self.declare_parameter("input_topic", "/human/right_wrist")
        self.declare_parameter("output_topic", "/teleop/delta_ee")
        self.declare_parameter("frame_id", "panda_link0")

        # Human wrist delta -> robot EE command scale
        self.declare_parameter("scale", 1.5)

        # Deadband to reduce jitter from MediaPipe
        self.declare_parameter("deadband", 0.5)

        # Clamp for safety. These values are interpreted as twist-like commands later.
        self.declare_parameter("max_cmd", 1.0)

        self.input_topic = str(self.get_parameter("input_topic").value)
        self.output_topic = str(self.get_parameter("output_topic").value)
        self.frame_id = str(self.get_parameter("frame_id").value)
        self.scale = float(self.get_parameter("scale").value)
        self.deadband = float(self.get_parameter("deadband").value)
        self.max_cmd = float(self.get_parameter("max_cmd").value)

        self.sub = self.create_subscription(
            PointStamped, self.input_topic, self.cb_right, 10
        )

        self.pub = self.create_publisher(
            PoseStamped, self.output_topic, 10
        )

        self.ref = None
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

    def cb_right(self, msg: PointStamped):
        p = msg.point

        # if self.ref is None:
        #     self.ref = (p.x, p.y, p.z)
        #     self.get_logger().info("Reference wrist position initialized")
        #     return

        # # Delta from initial wrist position
        # dx = p.x - self.ref[0]
        # dy = p.y - self.ref[1]
        # dz = p.z - self.ref[2]




        # Delta from previous wrist position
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

        # Coordinate mapping:
        # MediaPipe world coords are not robot coords.
        # This is a simple initial mapping for Panda demo.
        #
        # Human wrist forward/back depth dz -> robot x
        # Human wrist left/right dx       -> robot y
        # Human wrist up/down dy          -> robot z, sign inverted
        cmd_x = self.clamp(self.scale * dz)
        cmd_y = self.clamp(self.scale * dx)
        cmd_z = self.clamp(-self.scale * dy)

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
