"""
Yawn Analyzer
=============
Monitors Mouth Aspect Ratio (MAR) to detect yawning.

Uses MediaPipe FaceMesh landmark indices for mouth tracking.
"""

import numpy as np
from scipy.spatial import distance as dist

import config


class YawnAnalyzer:
    """Analyzes mouth landmarks to detect yawning using the MAR algorithm."""

    def __init__(self):
        """Initialize yawn tracking state."""
        self.mar_threshold = config.MAR_THRESHOLD
        self.consec_frames_threshold = config.MAR_CONSEC_FRAMES

        # Counters
        self.yawn_frame_counter = 0
        self.yawn_count = 0

        # State
        self.is_yawning = False
        self.current_mar = 0.0

        # MAR smoothing buffer (3-frame rolling average)
        self._mar_buf = []
        self._smooth_frames = 3

    @staticmethod
    def compute_mar(mouth):
        """
        Compute the Mouth Aspect Ratio (MAR).

        Uses 6 mouth landmarks:
            P1 = left corner (78)
            P2 = upper outer (81)
            P3 = upper center (13)
            P4 = right corner (308)
            P5 = lower outer (402)
            P6 = lower center (14)

        MAR = (||P2 - P6|| + ||P3 - P5||) / (2 * ||P1 - P4||)

        Args:
            mouth: numpy array of 6 (x, y) mouth landmark points.

        Returns:
            Float MAR value.
        """
        # Vertical distances
        v1 = dist.euclidean(mouth[1], mouth[5])  # upper-outer to lower-center
        v2 = dist.euclidean(mouth[2], mouth[4])  # upper-center to lower-outer

        # Horizontal distance
        h = dist.euclidean(mouth[0], mouth[3])    # left corner to right corner

        # Avoid division by zero
        if h == 0:
            return 0.0

        mar = (v1 + v2) / (2.0 * h)
        return mar

    def analyze(self, mouth_landmarks):
        """
        Analyze mouth landmarks and update yawn state.

        Args:
            mouth_landmarks: numpy array of 6 mouth landmarks.

        Returns:
            dict with analysis results:
                - mar: current MAR value
                - is_yawning: bool
                - yawn_frames: consecutive yawn frames
                - yawn_count: total yawns detected
        """
        raw_mar = self.compute_mar(mouth_landmarks)

        # Rolling average smoothing
        self._mar_buf.append(raw_mar)
        if len(self._mar_buf) > self._smooth_frames:
            self._mar_buf.pop(0)
        self.current_mar = sum(self._mar_buf) / len(self._mar_buf)

        if self.current_mar > self.mar_threshold:
            self.yawn_frame_counter += 1

            if (self.yawn_frame_counter >= self.consec_frames_threshold
                    and not self.is_yawning):
                self.yawn_count += 1
                self.is_yawning = True
        else:
            self.yawn_frame_counter = 0
            self.is_yawning = False

        return {
            "mar": round(self.current_mar, 3),
            "is_yawning": self.is_yawning,
            "yawn_frames": self.yawn_frame_counter,
            "yawn_count": self.yawn_count,
        }

    def reset(self):
        """Reset all counters, state, and smoothing buffer."""
        self.yawn_frame_counter = 0
        self.yawn_count = 0
        self.is_yawning = False
        self.current_mar = 0.0
        self._mar_buf = []
