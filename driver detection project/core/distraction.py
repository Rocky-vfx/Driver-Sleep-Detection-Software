"""
Distraction Analyzer
====================
Uses head pose estimation via solvePnP to detect driver distraction.

Uses MediaPipe FaceMesh landmark indices for 2D-3D correspondence.

Fixes applied:
  - Replaced broken cv2.decomposeProjectionMatrix with direct
    rotation-matrix-to-Euler math (ZYX convention).
  - Added 5-frame angle smoothing to eliminate noisy false positives.
  - Improved focal-length estimate: uses (w + h) / 2 instead of just w.
  - Fixed is_distracted persistence: state resets correctly when
    driver looks forward again.
"""

import math
import cv2
import numpy as np

import config

# Number of frames used for angle smoothing (larger = smoother, more lag)
_SMOOTH_FRAMES = 5


class DistractionAnalyzer:
    """Estimates head pose to determine if the driver is distracted."""

    def __init__(self):
        """Initialize head pose estimation parameters."""
        self.yaw_threshold = config.HEAD_YAW_THRESHOLD
        self.pitch_threshold = config.HEAD_PITCH_THRESHOLD
        self.consec_frames_threshold = config.HEAD_POSE_CONSEC_FRAMES

        # 3D model points (OpenCV canonical face model, mm scale)
        # Correspond to MediaPipe landmarks: 1, 199, 33, 263, 61, 291
        self.model_points = np.array([
            (0.0, 0.0, 0.0),        # Nose tip          (1)
            (0.0, -330.0, -65.0),       # Chin              (199)
            (-225.0, 170.0, -135.0),      # Left eye corner   (33)
            (225.0, 170.0, -135.0),      # Right eye corner  (263)
            (-150.0, -150.0, -125.0),     # Left mouth corner (61)
            (150.0, -150.0, -125.0),     # Right mouth corner(291)
        ], dtype=np.float64)

        # Counters
        self.distracted_frame_counter = 0
        self.distraction_alerts = 0

        # State
        self.is_distracted = False
        self.current_yaw = 0.0
        self.current_pitch = 0.0
        self.current_roll = 0.0

        # Camera matrix (built once per frame size)
        self._camera_matrix = None
        self._dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        # Angle smoothing ring buffer  [(pitch, yaw, roll), ...]
        self._angle_buf = []

    # ------------------------------------------------------------------
    # Camera matrix
    # ------------------------------------------------------------------

    def _get_camera_matrix(self, frame_shape):
        """
        Build a pinhole camera matrix from frame dimensions.

        Uses the average of width and height as focal length, which is
        a better approximation than just using width for typical webcams.

        Args:
            frame_shape: (height, width, channels).

        Returns:
            3×3 numpy float64 camera intrinsic matrix.
        """
        h, w = frame_shape[:2]
        focal_length = (w + h) / 2.0   # Better estimate than bare w
        cx, cy = w / 2.0, h / 2.0

        return np.array([
            [focal_length, 0.0, cx],
            [0.0, focal_length, cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

    # ------------------------------------------------------------------
    # Euler angle extraction  (replaces broken decomposeProjectionMatrix)
    # ------------------------------------------------------------------

    @staticmethod
    def _rotation_matrix_to_euler(R):
        """
        Convert a 3×3 rotation matrix to Euler angles (ZYX / pitch-yaw-roll).

        Uses the standard aerospace singularity-safe decomposition.

        Args:
            R: 3×3 numpy rotation matrix.

        Returns:
            Tuple (pitch, yaw, roll) in degrees.
        """
        # Check for gimbal-lock singularity
        sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        singular = sy < 1e-6

        if not singular:
            pitch = math.atan2(R[2, 1], R[2, 2])
            yaw = math.atan2(-R[2, 0], sy)
            roll = math.atan2(R[1, 0], R[0, 0])
        else:
            # Gimbal lock — roll is undefined; set to 0
            pitch = math.atan2(-R[1, 2], R[1, 1])
            yaw = math.atan2(-R[2, 0], sy)
            roll = 0.0

        return (
            math.degrees(pitch),
            math.degrees(yaw),
            math.degrees(roll),
        )

    def _rotation_to_euler(self, rotation_vector):
        """
        Convert an OpenCV rotation vector to smoothed Euler angles.

        Args:
            rotation_vector: 3×1 rotation vector from cv2.solvePnP.

        Returns:
            Tuple (pitch, yaw, roll) in degrees (smoothed).
        """
        R, _ = cv2.Rodrigues(rotation_vector)
        pitch, yaw, roll = self._rotation_matrix_to_euler(R)

        # Rolling average over last _SMOOTH_FRAMES frames
        self._angle_buf.append((pitch, yaw, roll))
        if len(self._angle_buf) > _SMOOTH_FRAMES:
            self._angle_buf.pop(0)

        n = len(self._angle_buf)
        avg_pitch = sum(a[0] for a in self._angle_buf) / n
        avg_yaw = sum(a[1] for a in self._angle_buf) / n
        avg_roll = sum(a[2] for a in self._angle_buf) / n

        return avg_pitch, avg_yaw, avg_roll

    # ------------------------------------------------------------------
    # Main analysis
    # ------------------------------------------------------------------

    def analyze(self, head_pose_points, frame_shape, eyes_closed=True):
        """
        Analyze head pose and update distraction state.

        Args:
            head_pose_points: numpy array of 6 (x, y) image points.
            frame_shape:      Shape of the current frame (h, w, c).
            eyes_closed:      bool indicating if eyes are currently closed.

        Returns:
            dict with keys: yaw, pitch, roll, is_distracted,
            distracted_frames, distraction_alerts, direction,
            nose_point, rotation_vector, translation_vector.
        """
        # Build camera matrix once
        if self._camera_matrix is None:
            self._camera_matrix = self._get_camera_matrix(frame_shape)

        image_points = head_pose_points.astype(np.float64)

        # Solve perspective-n-point
        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.model_points,
            image_points,
            self._camera_matrix,
            self._dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return self._default_result()

        # Smoothed Euler angles
        pitch, yaw, roll = self._rotation_to_euler(rotation_vector)

        self.current_pitch = pitch
        self.current_yaw = yaw
        self.current_roll = roll

        direction = self._get_direction(yaw, pitch)

        # Distraction logic: only distracted if looking away AND eyes are
        # closed
        is_looking_away = (
            abs(yaw) > self.yaw_threshold or
            abs(pitch) > self.pitch_threshold
        )

        if is_looking_away and eyes_closed:
            self.distracted_frame_counter += 1
            if (self.distracted_frame_counter >= self.consec_frames_threshold
                    and not self.is_distracted):
                self.distraction_alerts += 1
            # Keep is_distracted True once threshold crossed
            if self.distracted_frame_counter >= self.consec_frames_threshold:
                self.is_distracted = True
        else:
            # Reset immediately when eyes open, or decay when looking forward
            # again
            if not eyes_closed:
                self.distracted_frame_counter = 0
                self.is_distracted = False
            else:
                self.distracted_frame_counter = max(
                    0, self.distracted_frame_counter - 1
                )
                if self.distracted_frame_counter == 0:
                    self.is_distracted = False

        nose_point = tuple(image_points[0].astype(int))

        return {
            "yaw": round(yaw, 1),
            "pitch": round(pitch, 1),
            "roll": round(roll, 1),
            "is_distracted": self.is_distracted,
            "distracted_frames": self.distracted_frame_counter,
            "distraction_alerts": self.distraction_alerts,
            "direction": direction,
            "nose_point": nose_point,
            "rotation_vector": rotation_vector,
            "translation_vector": translation_vector,
        }

    # ------------------------------------------------------------------
    # Direction label
    # ------------------------------------------------------------------

    def _get_direction(self, yaw, pitch):
        """Determine the textual direction the driver is facing."""
        if abs(yaw) <= 12 and abs(pitch) <= 12:
            return "Forward"

        directions = []
        if yaw < -self.yaw_threshold:
            directions.append("Right")
        elif yaw > self.yaw_threshold:
            directions.append("Left")

        if pitch < -self.pitch_threshold:
            directions.append("Up")
        elif pitch > self.pitch_threshold:
            directions.append("Down")

        return " & ".join(directions) if directions else "Slight Turn"

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _default_result(self):
        """Return a safe default dict when solvePnP fails."""
        return {
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "is_distracted": False,
            "distracted_frames": 0,
            "distraction_alerts": self.distraction_alerts,
            "direction": "Unknown",
            "nose_point": (0, 0),
            "rotation_vector": None,
            "translation_vector": None,
        }

    def draw_pose_axis(
            self,
            frame,
            rotation_vector,
            translation_vector,
            nose_point):
        """
        Draw 3D axes on the face to visualise head pose.

        Args:
            frame:              BGR image to draw on.
            rotation_vector:    From solvePnP.
            translation_vector: From solvePnP.
            nose_point:         2-D nose tip pixel coordinates.
        """
        if rotation_vector is None or self._camera_matrix is None:
            return

        axis_length = 80.0
        axis_points = np.array([
            [axis_length, 0.0, 0.0],   # X — red
            [0.0, axis_length, 0.0],   # Y — green
            [0.0, 0.0, axis_length],  # Z — blue
        ], dtype=np.float64)

        try:
            projected, _ = cv2.projectPoints(
                axis_points,
                rotation_vector,
                translation_vector,
                self._camera_matrix,
                self._dist_coeffs,
            )
        except cv2.error:
            return

        origin = nose_point
        p_x = tuple(projected[0].ravel().astype(int))
        p_y = tuple(projected[1].ravel().astype(int))
        p_z = tuple(projected[2].ravel().astype(int))

        cv2.line(frame, origin, p_x, (0, 0, 255), 2)  # X — Red
        cv2.line(frame, origin, p_y, (0, 255, 0), 2)  # Y — Green
        cv2.line(frame, origin, p_z, (255, 0, 0), 2)  # Z — Blue

    def reset(self):
        """Reset all counters, state, and the smoothing buffer."""
        self.distracted_frame_counter = 0
        self.distraction_alerts = 0
        self.is_distracted = False
        self.current_yaw = 0.0
        self.current_pitch = 0.0
        self.current_roll = 0.0
        self._angle_buf = []
