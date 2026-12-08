"""
Face & Landmark Detector (MediaPipe Tasks API)
================================================
Handles face detection and 478-point facial landmark prediction
using Google's MediaPipe FaceLandmarker (Tasks API).
Part of DRIVESAFEAI: Driver Detection Project.

Requires: models/face_landmarker.task
"""

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import config


class FaceDetector:
    """Detects faces and extracts facial landmarks using MediaPipe FaceLandmarker."""

    def __init__(self):
        """Initialize MediaPipe FaceLandmarker."""
        model_path = "models/face_landmarker.task"

        base_options = python.BaseOptions(model_asset_path=model_path)

        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )

        self.landmarker = vision.FaceLandmarker.create_from_options(options)

        # Store landmark index sets from config
        self.left_eye_indices = config.LEFT_EYE
        self.right_eye_indices = config.RIGHT_EYE
        self.mouth_indices = config.MOUTH_LANDMARKS
        self.head_pose_indices = config.HEAD_POSE_LANDMARKS

        print("  [+] MediaPipe FaceLandmarker initialized (478 landmarks)")

    def process_frame(self, frame):
        """
        Process a BGR frame and return face landmark results.

        Args:
            frame: BGR image (numpy array).

        Returns:
            FaceLandmarkerResult or None if no face found.
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Detect landmarks
        result = self.landmarker.detect(mp_image)
        return result

    def get_landmark_coords(self, face_landmarks, frame_shape, indices):
        """
        Extract specific landmark coordinates as pixel positions.

        Args:
            face_landmarks: List of NormalizedLandmark from result.
            frame_shape: Tuple of (height, width, channels).
            indices: List of landmark indices to extract.

        Returns:
            numpy array of shape (len(indices), 2) with (x, y) pixel coords.
        """
        h, w = frame_shape[:2]
        coords = []
        for idx in indices:
            lm = face_landmarks[idx]
            coords.append([int(lm.x * w), int(lm.y * h)])
        return np.array(coords, dtype=np.float64)

    def get_eye_landmarks(self, face_landmarks, frame_shape):
        """
        Extract left and right eye landmark coordinates.

        Args:
            face_landmarks: List of NormalizedLandmark.
            frame_shape: Frame dimensions.

        Returns:
            Tuple of (left_eye, right_eye) numpy arrays, each shape (6, 2).
        """
        left_eye = self.get_landmark_coords(face_landmarks, frame_shape,
                                            self.left_eye_indices)
        right_eye = self.get_landmark_coords(face_landmarks, frame_shape,
                                             self.right_eye_indices)
        return left_eye, right_eye

    def get_mouth_landmarks(self, face_landmarks, frame_shape):
        """
        Extract mouth landmark coordinates.

        Args:
            face_landmarks: List of NormalizedLandmark.
            frame_shape: Frame dimensions.

        Returns:
            numpy array of mouth landmarks.
        """
        return self.get_landmark_coords(face_landmarks, frame_shape,
                                        self.mouth_indices)

    def get_head_pose_landmarks(self, face_landmarks, frame_shape):
        """
        Extract the 6 landmarks used for head pose estimation.

        Args:
            face_landmarks: List of NormalizedLandmark.
            frame_shape: Frame dimensions.

        Returns:
            numpy array of shape (6, 2).
        """
        return self.get_landmark_coords(face_landmarks, frame_shape,
                                        self.head_pose_indices)

    def draw_landmarks_on_frame(
        self,
        frame,
        face_landmarks,
        indices,
        color=(
            0,
            255,
            0)):
        """
        Draw specific landmarks and their convex hull on the frame.

        Args:
            frame: BGR image to draw on.
            face_landmarks: List of NormalizedLandmark.
            indices: List of landmark indices to draw.
            color: BGR color tuple.
        """
        h, w = frame.shape[:2]
        points = []
        for idx in indices:
            lm = face_landmarks[idx]
            x, y = int(lm.x * w), int(lm.y * h)
            points.append([x, y])
            cv2.circle(frame, (x, y), 2, color, -1)

        if len(points) > 2:
            hull = cv2.convexHull(np.array(points))
            cv2.drawContours(frame, [hull], -1, color, 1)

    def draw_face_mesh(self, frame, face_landmarks):
        """
        Draw face mesh connections on the frame.

        Args:
            frame: BGR image.
            face_landmarks: List of NormalizedLandmark.
        """
        h, w = frame.shape[:2]

        # Draw the tessellation connections manually
        # Using a subset of connections for performance
        FACE_OVAL = [
            10,
            338,
            297,
            332,
            284,
            251,
            389,
            356,
            454,
            323,
            361,
            288,
            397,
            365,
            379,
            378,
            400,
            377,
            152,
            148,
            176,
            149,
            150,
            136,
            172,
            58,
            132,
            93,
            234,
            127,
            162,
            21,
            54,
            103,
            67,
            109,
            10]

        for i in range(len(FACE_OVAL) - 1):
            lm1 = face_landmarks[FACE_OVAL[i]]
            lm2 = face_landmarks[FACE_OVAL[i + 1]]
            x1, y1 = int(lm1.x * w), int(lm1.y * h)
            x2, y2 = int(lm2.x * w), int(lm2.y * h)
            cv2.line(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)

    def close(self):
        """Release MediaPipe resources."""
        self.landmarker.close()
