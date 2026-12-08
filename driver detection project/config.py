"""
DRIVESAFEAI Configuration
=========================
Central configuration for all detection thresholds, camera settings,
and UI parameters. Tune these values to match your environment.

Uses MediaPipe FaceMesh (478 landmarks) instead of dlib.
"""

# ─── Camera Settings ───────────────────────────────────────────────
CAMERA_INDEX = 0                    # Default camera (0 = built-in webcam)
FRAME_WIDTH = 960                   # Capture width
FRAME_HEIGHT = 720                  # Capture height

# ─── Drowsiness Detection (EAR) ───────────────────────────────────
EAR_THRESHOLD = 0.21                # Below this = eyes considered closed
EAR_CONSEC_FRAMES = 18              # Consecutive closed-eye frames to trigger alert
BLINK_CONSEC_FRAMES = 3             # Frames for a normal blink (not drowsy)
# Frames to average EAR over (reduces flicker)
EAR_SMOOTH_FRAMES = 3

# ─── Yawn Detection (MAR) ─────────────────────────────────────────
# Above this = mouth considered open (yawning)
MAR_THRESHOLD = 0.55
MAR_CONSEC_FRAMES = 12              # Consecutive yawn frames to trigger alert

# ─── Distraction Detection (Head Pose) ────────────────────────────
HEAD_YAW_THRESHOLD = 35             # Degrees of yaw deviation to flag distraction
HEAD_PITCH_THRESHOLD = 30           # Degrees of pitch deviation to flag distraction
HEAD_POSE_CONSEC_FRAMES = 20        # Consecutive frames before distraction alert
HEAD_POSE_SMOOTH_FRAMES = 5         # Frames to smooth head-pose angles over

# ─── MediaPipe FaceMesh Landmark Indices ──────────────────────────
# Left eye (6 points matching EAR formula layout)
LEFT_EYE = [362, 385, 387, 263, 373, 380]

# Right eye (6 points matching EAR formula layout)
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# Inner mouth (upper & lower lips for MAR)
UPPER_LIP = [13]
LOWER_LIP = [14]
LEFT_MOUTH = [78]
RIGHT_MOUTH = [308]
MOUTH_LANDMARKS = [78, 81, 13, 308, 402, 14]  # 6 points for MAR

# Nose tip
NOSE_TIP = 1

# Head pose reference landmarks
# Nose tip(1), Chin(199), Left eye corner(33), Right eye corner(263),
# Left mouth(61), Right mouth(291)
HEAD_POSE_LANDMARKS = [1, 199, 33, 263, 61, 291]

# ─── Alert Settings ───────────────────────────────────────────────
ALERT_SOUND_PATH = "sounds/alert.wav"
ALERT_COOLDOWN_SECONDS = 3.0        # Minimum time between repeated alerts

# ─── UI / HUD Settings ────────────────────────────────────────────
# Colors (BGR format for OpenCV)
COLOR_SAFE = (0, 200, 80)           # Green
COLOR_WARNING = (0, 200, 255)       # Yellow/Orange
COLOR_DANGER = (0, 0, 255)          # Red
COLOR_INFO = (255, 180, 0)          # Light blue
COLOR_TEXT = (255, 255, 255)        # White
COLOR_BG_DARK = (30, 30, 30)        # Dark background
COLOR_BG_PANEL = (40, 40, 50)       # Panel background

# HUD dimensions
HUD_PANEL_WIDTH = 280               # Side panel width
HUD_OPACITY = 0.7                   # Panel transparency

# Font settings
FONT_SCALE_TITLE = 0.7
FONT_SCALE_BODY = 0.5
FONT_SCALE_ALERT = 1.0
FONT_THICKNESS = 2
