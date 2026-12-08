"""
Drowsiness Analyzer
====================
Monitors Eye Aspect Ratio (EAR) to detect drowsiness and blinks.

Uses MediaPipe FaceMesh landmark indices for eye tracking.
Smoothing over EAR_SMOOTH_FRAMES frames to reduce false positives.
"""

import numpy as np
from scipy.spatial import distance as dist

import config


class DrowsinessAnalyzer:
    """Analyzes eye landmarks to detect drowsiness using the EAR algorithm."""

    def __init__(self):
        """Initialize drowsiness tracking state."""
        self.ear_threshold = config.EAR_THRESHOLD
        self.consec_frames_threshold = config.EAR_CONSEC_FRAMES
        self.blink_frames_threshold = config.BLINK_CONSEC_FRAMES
        self._smooth_frames = getattr(config, 'EAR_SMOOTH_FRAMES', 3)

        # Counters
        self.closed_frame_counter = 0
        self.blink_counter = 0
        self.drowsy_alerts = 0

        # State
        self.is_drowsy = False
        self.current_ear = 0.0

        # EAR smoothing buffer
        self._ear_buf = []

    @staticmethod
    def compute_ear(eye):
        """
        Compute the Eye Aspect Ratio (EAR) for a single eye.

        The EAR formula:
            EAR = (||P2 - P6|| + ||P3 - P5||) / (2 * ||P1 - P4||)

        Where P1-P6 are the 6 eye landmark points arranged as:
            P1 = outer corner, P2 = upper-outer, P3 = upper-inner,
            P4 = inner corner, P5 = lower-inner, P6 = lower-outer

        Args:
            eye: numpy array of 6 (x, y) eye landmark points.

        Returns:
            Float EAR value.
        """
        # Compute vertical distances
        v1 = dist.euclidean(eye[1], eye[5])  # P2 - P6
        v2 = dist.euclidean(eye[2], eye[4])  # P3 - P5

        # Compute horizontal distance
        h = dist.euclidean(eye[0], eye[3])   # P1 - P4

        # Avoid division by zero
        if h == 0:
            return 0.0

        ear = (v1 + v2) / (2.0 * h)
        return ear

    def analyze(self, left_eye, right_eye):
        """
        Analyze both eyes and update drowsiness state.

        Args:
            left_eye: numpy array of left eye landmarks (6 points).
            right_eye: numpy array of right eye landmarks (6 points).

        Returns:
            dict with analysis results:
                - ear: average EAR value
                - is_drowsy: bool
                - closed_frames: consecutive closed frames count
                - blink_count: total blinks detected
                - drowsy_alerts: total drowsy alerts triggered
        """
        # Compute EAR for each eye
        left_ear = self.compute_ear(left_eye)
        right_ear = self.compute_ear(right_eye)

        # Raw average EAR
        raw_ear = (left_ear + right_ear) / 2.0

        # Rolling average smoothing
        self._ear_buf.append(raw_ear)
        if len(self._ear_buf) > self._smooth_frames:
            self._ear_buf.pop(0)
        self.current_ear = sum(self._ear_buf) / len(self._ear_buf)

        # Check if eyes are below threshold
        if self.current_ear < self.ear_threshold:
            self.closed_frame_counter += 1

            # Check for drowsiness (eyes closed too long)
            if self.closed_frame_counter >= self.consec_frames_threshold:
                if not self.is_drowsy:
                    self.drowsy_alerts += 1
                self.is_drowsy = True
        else:
            # Eyes opened — check if it was a blink
            if (self.blink_frames_threshold <= self.closed_frame_counter
                    < self.consec_frames_threshold):
                self.blink_counter += 1

            self.closed_frame_counter = 0
            self.is_drowsy = False

        return {
            "ear": round(self.current_ear, 3),
            "is_drowsy": self.is_drowsy,
            "closed_frames": self.closed_frame_counter,
            "blink_count": self.blink_counter,
            "drowsy_alerts": self.drowsy_alerts,
        }

    def reset(self):
        """Reset all counters, state, and smoothing buffer."""
        self.closed_frame_counter = 0
        self.blink_counter = 0
        self.drowsy_alerts = 0
        self.is_drowsy = False
        self.current_ear = 0.0
        self._ear_buf = []
