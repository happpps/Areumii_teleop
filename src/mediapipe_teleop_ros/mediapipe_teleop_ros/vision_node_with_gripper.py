#!/usr/bin/env python3
import math
import os
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


LS, LE, LW = 11, 13, 15
RS, RE, RW = 12, 14, 16


class VisionNode(Node):
    def __init__(self):
        super().__init__('vision_node')

        self.declare_parameter("camera_index", 0)
        self.declare_parameter("model_path", "./pose_landmarker_full.task")
        self.declare_parameter("frame_id", "teleop_frame")
        self.declare_parameter("rate_hz", 15.0)
        self.declare_parameter("show_window", True)
        self.declare_parameter("mirror_view", True)

        # Depth reconstruction options
        self.declare_parameter("min_visibility", 0.5)
        self.declare_parameter("scale_alpha", 0.25)      # EMA smoothing for pixel/metric scale
        self.declare_parameter("point_alpha", 0.35)      # EMA smoothing for published wrist point

        # Display options
        self.declare_parameter("draw_arm", True)          # master switch
        self.declare_parameter("draw_left_arm", True)     # left arm overlay + labels
        self.declare_parameter("draw_right_arm", True)    # right arm overlay + labels
        self.declare_parameter("draw_coordinates", True)

        # Hand / gripper options
        # Requires MediaPipe hand_landmarker.task. If the file is missing, arm tracking still runs.
        self.declare_parameter("enable_hand_gripper", True)
        self.declare_parameter("hand_model_path", "./hand_landmarker.task")
        self.declare_parameter("gripper_command_topic", "/right_gripper_controller/joint_trajectory")
        self.declare_parameter("gripper_joint_name", "right_gripper_joint")
        self.declare_parameter("gripper_open_position", 0.04)
        self.declare_parameter("gripper_closed_position", 0.0)
        self.declare_parameter("gripper_move_time", 0.5)
        self.declare_parameter("gesture_confirm_frames", 3)
        self.declare_parameter("draw_hand", True)

        self.camera_index = int(self.get_parameter("camera_index").value)
        self.model_path = str(self.get_parameter("model_path").value)
        self.frame_id = str(self.get_parameter("frame_id").value)
        self.rate_hz = float(self.get_parameter("rate_hz").value)
        self.show_window = bool(self.get_parameter("show_window").value)
        self.mirror_view = bool(self.get_parameter("mirror_view").value)
        self.min_visibility = float(self.get_parameter("min_visibility").value)
        self.scale_alpha = float(self.get_parameter("scale_alpha").value)
        self.point_alpha = float(self.get_parameter("point_alpha").value)
        self.draw_arm = bool(self.get_parameter("draw_arm").value)
        self.draw_left_arm = bool(self.get_parameter("draw_left_arm").value)
        self.draw_right_arm = bool(self.get_parameter("draw_right_arm").value)
        self.draw_coordinates = bool(self.get_parameter("draw_coordinates").value)
        self.enable_hand_gripper = bool(self.get_parameter("enable_hand_gripper").value)
        self.hand_model_path = str(self.get_parameter("hand_model_path").value)
        self.gripper_command_topic = str(self.get_parameter("gripper_command_topic").value)
        self.gripper_joint_name = str(self.get_parameter("gripper_joint_name").value)
        self.gripper_open_position = float(self.get_parameter("gripper_open_position").value)
        self.gripper_closed_position = float(self.get_parameter("gripper_closed_position").value)
        self.gripper_move_time = float(self.get_parameter("gripper_move_time").value)
        self.gesture_confirm_frames = int(self.get_parameter("gesture_confirm_frames").value)
        self.draw_hand = bool(self.get_parameter("draw_hand").value)

        self.pub_rs = self.create_publisher(PointStamped, '/human/right_shoulder', 10)
        self.pub_re = self.create_publisher(PointStamped, '/human/right_elbow', 10)
        self.pub_rw = self.create_publisher(PointStamped, '/human/right_wrist', 10)

        self.pub_ls = self.create_publisher(PointStamped, '/human/left_shoulder', 10)
        self.pub_le = self.create_publisher(PointStamped, '/human/left_elbow', 10)
        self.pub_lw = self.create_publisher(PointStamped, '/human/left_wrist', 10)

        self.gripper_pub = self.create_publisher(
            JointTrajectory,
            self.gripper_command_topic,
            10
        )

        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera index {self.camera_index}")

        BaseOptions = python.BaseOptions
        PoseLandmarker = vision.PoseLandmarker
        pose_options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=self.model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = PoseLandmarker.create_from_options(pose_options)

        self.hand_landmarker = None
        if self.enable_hand_gripper:
            if os.path.exists(self.hand_model_path):
                HandLandmarker = vision.HandLandmarker
                hand_options = vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=self.hand_model_path),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.5,
                    min_hand_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self.hand_landmarker = HandLandmarker.create_from_options(hand_options)
            else:
                self.get_logger().warn(
                    f"Hand model not found: {self.hand_model_path}. Gripper gesture control disabled."
                )

        self.t0 = time.time()

        self.scale_m_per_norm = None
        self.prev_left_wrist = None
        self.prev_right_wrist = None

        self.pending_gesture = None
        self.pending_gesture_count = 0
        self.current_gripper_gesture = None

        self.timer = self.create_timer(1.0 / self.rate_hz, self.tick)
        self.get_logger().info("Started vision_node with arm-length depth reconstruction")
        if self.hand_landmarker is not None:
            self.get_logger().info(
                f"Hand gripper control enabled: open hand -> {self.gripper_open_position}, "
                f"fist -> {self.gripper_closed_position}, topic={self.gripper_command_topic}"
            )

    def publish_point(self, pub, xyz):
        msg = PointStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.point.x = float(xyz[0])
        msg.point.y = float(xyz[1])
        msg.point.z = float(xyz[2])
        pub.publish(msg)

    def visibility_ok(self, img_landmarks, indices):
        for idx in indices:
            p = img_landmarks[idx]
            visibility = getattr(p, "visibility", 1.0)
            presence = getattr(p, "presence", 1.0)
            if visibility < self.min_visibility or presence < self.min_visibility:
                return False
        return True

    def dist3(self, world_landmarks, a, b):
        pa = world_landmarks[a]
        pb = world_landmarks[b]
        return math.sqrt((pa.x - pb.x) ** 2 + (pa.y - pb.y) ** 2 + (pa.z - pb.z) ** 2)

    def vec2_norm(self, img_landmarks, a, b, aspect):
        """
        Return image-plane vector in normalized-width units.
        x is normalized by image width, y is also converted to width units using h / w.
        """
        pa = img_landmarks[a]
        pb = img_landmarks[b]
        dx = pb.x - pa.x
        dy = (pb.y - pa.y) * aspect
        return dx, dy

    def dist2_norm(self, img_landmarks, a, b, aspect):
        dx, dy = self.vec2_norm(img_landmarks, a, b, aspect)
        return math.sqrt(dx * dx + dy * dy)

    def signed_depth_from_length(self, img_landmarks, parent_idx, child_idx, segment_len_m, segment_proj_m):
        """
        Estimate depth component from 3D bone length and 2D projected length.
        MediaPipe normalized landmark z convention: smaller z is closer to the camera.
        Here, positive output means farther from the camera than the parent.
        """
        depth_mag = math.sqrt(max(segment_len_m * segment_len_m - segment_proj_m * segment_proj_m, 0.0))
        dz_hint = img_landmarks[child_idx].z - img_landmarks[parent_idx].z
        sign = 1.0 if dz_hint >= 0.0 else -1.0
        return sign * depth_mag

    def update_metric_scale(self, img_landmarks, world_landmarks, aspect):
        """
        Estimate meter-per-normalized-image-unit scale using shoulder width.
        """
        shoulder_width_m = self.dist3(world_landmarks, LS, RS)
        shoulder_width_norm = self.dist2_norm(img_landmarks, LS, RS, aspect)

        if shoulder_width_m <= 1e-6 or shoulder_width_norm <= 1e-6:
            return self.scale_m_per_norm

        new_scale = shoulder_width_m / shoulder_width_norm
        if self.scale_m_per_norm is None:
            self.scale_m_per_norm = new_scale
        else:
            a = max(0.0, min(1.0, self.scale_alpha))
            self.scale_m_per_norm = (1.0 - a) * self.scale_m_per_norm + a * new_scale
        return self.scale_m_per_norm

    def smooth_point(self, prev, current):
        if prev is None:
            return current
        a = max(0.0, min(1.0, self.point_alpha))
        return tuple((1.0 - a) * prev[i] + a * current[i] for i in range(3))

    def reconstruct_arm_points(self, img_landmarks, world_landmarks, shoulder_idx, elbow_idx, wrist_idx, aspect):
        """
        Reconstruct shoulder, elbow, wrist coordinates relative to the shoulder.

        Output convention after requested y flip:
          x: right direction in image plane [m]
          y: downward direction in image plane [m]
          z: depth relative to shoulder [m], positive = farther from camera
        """
        scale = self.update_metric_scale(img_landmarks, world_landmarks, aspect)
        if scale is None:
            return None

        upper_len_m = self.dist3(world_landmarks, shoulder_idx, elbow_idx)
        forearm_len_m = self.dist3(world_landmarks, elbow_idx, wrist_idx)

        se_dx_n, se_dy_n = self.vec2_norm(img_landmarks, shoulder_idx, elbow_idx, aspect)
        ew_dx_n, ew_dy_n = self.vec2_norm(img_landmarks, elbow_idx, wrist_idx, aspect)
        sw_dx_n, sw_dy_n = self.vec2_norm(img_landmarks, shoulder_idx, wrist_idx, aspect)

        se_proj_m = math.sqrt((se_dx_n * scale) ** 2 + (se_dy_n * scale) ** 2)
        ew_proj_m = math.sqrt((ew_dx_n * scale) ** 2 + (ew_dy_n * scale) ** 2)

        elbow_z = self.signed_depth_from_length(
            img_landmarks, shoulder_idx, elbow_idx, upper_len_m, se_proj_m
        )
        wrist_z = elbow_z + self.signed_depth_from_length(
            img_landmarks, elbow_idx, wrist_idx, forearm_len_m, ew_proj_m
        )

        shoulder_xyz = (0.0, 0.0, 0.0)
        elbow_xyz = (
            se_dx_n * scale,
            se_dy_n * scale,   # y is now positive downward in the image
            elbow_z,
        )
        wrist_xyz = (
            sw_dx_n * scale,
            sw_dy_n * scale,   # y is now positive downward in the image
            wrist_z,
        )

        return {
            "shoulder": shoulder_xyz,
            "elbow": elbow_xyz,
            "wrist": wrist_xyz,
        }

    def draw_landmark(self, img, landmark, color):
        h, w, _ = img.shape
        cx = int(landmark.x * w)
        cy = int(landmark.y * h)
        cv2.circle(img, (cx, cy), 6, color, -1)
        return (cx, cy)

    def draw_arm_overlay(self, display, img_landmarks, shoulder_idx, elbow_idx, wrist_idx, color):
        ps = self.draw_landmark(display, img_landmarks[shoulder_idx], color)
        pe = self.draw_landmark(display, img_landmarks[elbow_idx], color)
        pw = self.draw_landmark(display, img_landmarks[wrist_idx], color)
        cv2.line(display, ps, pe, color, 2)
        cv2.line(display, pe, pw, color, 2)

    def draw_text_with_bg(self, img, text, org, color=(255, 255, 255), scale=0.44):
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 1
        pad = 5

        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
        x, y = org
        top = y - th - pad
        bottom = y + baseline + pad
        left = x - pad
        right = x + tw + pad

        cv2.rectangle(img, (left, top), (right, bottom), (0, 0, 0), -1)
        cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)

    def landmark_to_pixel(self, img, landmark):
        h, w, _ = img.shape
        cx = int(landmark.x * w)
        cy = int(landmark.y * h)
        cx = max(0, min(w - 1, cx))
        cy = max(0, min(h - 1, cy))
        return cx, cy

    def draw_joint_coordinate_label(self, display, img_landmarks, joint_idx, xyz, label, color):
        if xyz is None:
            return

        h, w, _ = display.shape
        px, py = self.landmark_to_pixel(display, img_landmarks[joint_idx])
        text = f"{label}: ({xyz[0]:+.3f}, {xyz[1]:+.3f}, {xyz[2]:+.3f})"

        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.44
        thickness = 1
        pad = 5
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

        # Put label near the joint. Flip left/down if it would leave the screen.
        x = px + 12
        y = py - 12
        if x + tw + 2 * pad > w:
            x = px - tw - 2 * pad - 12
        if y - th - pad < 0:
            y = py + th + pad + 12
        if y + baseline + pad > h:
            y = py - 12

        x = max(pad, min(w - tw - pad, x))
        y = max(th + pad, min(h - baseline - pad, y))

        cv2.line(display, (px, py), (x, y - th // 2), color, 1)
        self.draw_text_with_bg(display, text, (x, y), color, scale=scale)

    def draw_arm_coordinate_labels(self, display, img_landmarks, arm_points, side_prefix, shoulder_idx, elbow_idx, wrist_idx, color):
        if arm_points is None:
            return
        self.draw_joint_coordinate_label(
            display, img_landmarks, shoulder_idx, arm_points["shoulder"], f"{side_prefix} shoulder", color
        )
        self.draw_joint_coordinate_label(
            display, img_landmarks, elbow_idx, arm_points["elbow"], f"{side_prefix} elbow", color
        )
        self.draw_joint_coordinate_label(
            display, img_landmarks, wrist_idx, arm_points["wrist"], f"{side_prefix} wrist", color
        )

    @staticmethod
    def lm_dist2(a, b, aspect=1.0):
        dx = a.x - b.x
        dy = (a.y - b.y) * aspect
        dz = getattr(a, "z", 0.0) - getattr(b, "z", 0.0)
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def choose_hand_for_right_wrist(self, hand_result, pose_img_landmarks, aspect):
        if not hand_result or not hand_result.hand_landmarks:
            return None

        if pose_img_landmarks is None:
            return hand_result.hand_landmarks[0]

        right_wrist = pose_img_landmarks[RW]
        best_hand = None
        best_dist = float("inf")
        for hand_lm in hand_result.hand_landmarks:
            # MediaPipe Hands landmark 0 is wrist. Pick the detected hand closest to pose right wrist.
            d = self.lm_dist2(hand_lm[0], right_wrist, aspect)
            if d < best_dist:
                best_dist = d
                best_hand = hand_lm
        return best_hand

    def classify_hand_gesture(self, hand_lm, aspect):
        """Return 'open', 'fist', or None from MediaPipe hand landmarks."""
        if hand_lm is None:
            return None

        wrist = hand_lm[0]
        # Index, middle, ring, pinky. Thumb is intentionally ignored because it is camera-angle dependent.
        fingers = [
            (5, 6, 8),
            (9, 10, 12),
            (13, 14, 16),
            (17, 18, 20),
        ]

        extended_count = 0
        curl_count = 0
        for mcp_idx, pip_idx, tip_idx in fingers:
            mcp = hand_lm[mcp_idx]
            pip = hand_lm[pip_idx]
            tip = hand_lm[tip_idx]

            wrist_to_tip = self.lm_dist2(wrist, tip, aspect)
            wrist_to_pip = self.lm_dist2(wrist, pip, aspect)
            mcp_to_tip = self.lm_dist2(mcp, tip, aspect)
            mcp_to_pip = self.lm_dist2(mcp, pip, aspect)

            if wrist_to_tip > wrist_to_pip * 1.15 and mcp_to_tip > mcp_to_pip * 1.10:
                extended_count += 1
            elif wrist_to_tip < wrist_to_pip * 1.05:
                curl_count += 1

        if extended_count >= 3:
            return "open"
        if curl_count >= 3:
            return "fist"
        return None

    def publish_gripper_position(self, position):
        msg = JointTrajectory()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.joint_names = [self.gripper_joint_name]

        point = JointTrajectoryPoint()
        point.positions = [float(position)]
        point.time_from_start.sec = int(self.gripper_move_time)
        point.time_from_start.nanosec = int((self.gripper_move_time % 1.0) * 1e9)
        msg.points.append(point)

        self.gripper_pub.publish(msg)

    def update_gripper_from_gesture(self, gesture):
        if gesture is None:
            self.pending_gesture = None
            self.pending_gesture_count = 0
            return

        if gesture == self.pending_gesture:
            self.pending_gesture_count += 1
        else:
            self.pending_gesture = gesture
            self.pending_gesture_count = 1

        if self.pending_gesture_count < self.gesture_confirm_frames:
            return

        if gesture == self.current_gripper_gesture:
            return

        if gesture == "fist":
            self.publish_gripper_position(self.gripper_closed_position)
            self.current_gripper_gesture = gesture
            self.get_logger().info("Gesture=fist -> gripper close")
        elif gesture == "open":
            self.publish_gripper_position(self.gripper_open_position)
            self.current_gripper_gesture = gesture
            self.get_logger().info("Gesture=open -> gripper open")

    def draw_hand_overlay(self, display, hand_lm, gesture):
        if hand_lm is None:
            return

        h, w, _ = display.shape
        pts = []
        for lm in hand_lm:
            x = max(0, min(w - 1, int(lm.x * w)))
            y = max(0, min(h - 1, int(lm.y * h)))
            pts.append((x, y))

        # Draw a simple hand skeleton.
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
            (5, 9), (9, 13), (13, 17),
        ]
        color = (255, 0, 255)
        for a, b in connections:
            cv2.line(display, pts[a], pts[b], color, 1)
        for p in pts:
            cv2.circle(display, p, 3, color, -1)

        if gesture is not None:
            label = "GRIPPER: CLOSE" if gesture == "fist" else "GRIPPER: OPEN"
            self.draw_text_with_bg(display, label, (pts[0][0] + 12, pts[0][1] - 12), color)

    def tick(self):
        ok, frame = self.cap.read()
        if not ok:
            self.get_logger().warn("Failed to read camera frame")
            return

        display = cv2.flip(frame, 1) if self.mirror_view else frame
        h, w, _ = display.shape
        aspect = h / float(w)

        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int((time.time() - self.t0) * 1000)

        result = self.landmarker.detect_for_video(mp_image, ts_ms)
        hand_result = None
        if self.hand_landmarker is not None:
            hand_result = self.hand_landmarker.detect_for_video(mp_image, ts_ms)

        left_arm_points = None
        right_arm_points = None
        img_lm = None
        selected_hand = None
        gesture = None

        if result.pose_landmarks and result.pose_world_landmarks:
            img_lm = result.pose_landmarks[0]
            world_lm = result.pose_world_landmarks[0]

            if self.visibility_ok(img_lm, [LS, LE, LW, RS]):
                left_arm_points = self.reconstruct_arm_points(img_lm, world_lm, LS, LE, LW, aspect)
                if left_arm_points is not None:
                    lw = self.smooth_point(self.prev_left_wrist, left_arm_points["wrist"])
                    self.prev_left_wrist = lw
                    left_arm_points["wrist"] = lw

                    self.publish_point(self.pub_ls, left_arm_points["shoulder"])
                    self.publish_point(self.pub_le, left_arm_points["elbow"])
                    self.publish_point(self.pub_lw, left_arm_points["wrist"])

            if self.visibility_ok(img_lm, [RS, RE, RW, LS]):
                right_arm_points = self.reconstruct_arm_points(img_lm, world_lm, RS, RE, RW, aspect)
                if right_arm_points is not None:
                    rw = self.smooth_point(self.prev_right_wrist, right_arm_points["wrist"])
                    self.prev_right_wrist = rw
                    right_arm_points["wrist"] = rw

                    self.publish_point(self.pub_rs, right_arm_points["shoulder"])
                    self.publish_point(self.pub_re, right_arm_points["elbow"])
                    self.publish_point(self.pub_rw, right_arm_points["wrist"])

        if self.hand_landmarker is not None:
            selected_hand = self.choose_hand_for_right_wrist(hand_result, img_lm, aspect)
            gesture = self.classify_hand_gesture(selected_hand, aspect)
            self.update_gripper_from_gesture(gesture)

        if self.show_window:
            if result.pose_landmarks:
                img_lm = result.pose_landmarks[0]

                if self.draw_arm and self.draw_left_arm:
                    self.draw_arm_overlay(display, img_lm, LS, LE, LW, (0, 255, 0))
                if self.draw_arm and self.draw_right_arm:
                    self.draw_arm_overlay(display, img_lm, RS, RE, RW, (0, 180, 255))

                if self.draw_coordinates and self.draw_left_arm:
                    self.draw_arm_coordinate_labels(
                        display, img_lm, left_arm_points, "L", LS, LE, LW, (0, 255, 0)
                    )
                if self.draw_coordinates and self.draw_right_arm:
                    self.draw_arm_coordinate_labels(
                        display, img_lm, right_arm_points, "R", RS, RE, RW, (0, 180, 255)
                    )

            if self.draw_hand and selected_hand is not None:
                self.draw_hand_overlay(display, selected_hand, gesture)

            cv2.imshow("mediapipe_teleop", display)
            if cv2.waitKey(1) & 0xFF == 27:
                rclpy.shutdown()

    def destroy_node(self):
        try:
            self.cap.release()
        except Exception:
            pass
        try:
            self.landmarker.close()
        except Exception:
            pass
        try:
            if self.hand_landmarker is not None:
                self.hand_landmarker.close()
        except Exception:
            pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        super().destroy_node()


def main():
    rclpy.init()
    node = VisionNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()