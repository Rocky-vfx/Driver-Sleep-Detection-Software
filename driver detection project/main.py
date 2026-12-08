"""
DRIVESAFEAI: Driver Detection Project -- Main Entry Point
=========================================================
AI-Powered Driver Monitoring System using MediaPipe FaceMesh.

This is the main application that ties together all modules:
  - Face & landmark detection (MediaPipe -- 478 landmarks)
  - Drowsiness analysis (EAR)
  - Yawn detection (MAR)
  - Distraction monitoring (Head Pose via solvePnP)
  - Real-time HUD dashboard
  - Audio & visual alerts

Usage:
    python main.py

Controls:
    Q - Quit
    R - Reset counters
    C - Switch camera
"""

import cv2
import sys
import time
import numpy as np

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import config
from core import FaceDetector, DrowsinessAnalyzer, DistractionAnalyzer, YawnAnalyzer, AlertManager
from ui import Dashboard
from utils.helpers import create_directories, generate_alert_sound


def print_banner():
    """Print the startup banner."""
    banner = """
  +======================================================+
  |                                                      |
  |      ____       _           __  __    _    ___       |
  |     |  _ \\ _ __(_)_   _____\\ \\/ /   / \\  |_ _|      |
  |     | | | | '__| \\ \\ / / _ \\\\  /   / _ \\  | |       |
  |     | |_| | |  | |\\ V /  __//  \\  / ___ \\ | |       |
  |     |____/|_|  |_| \\_/ \\___/_/\\_\\/_/   \\_\\___|      |
  |                                                      |
  |       AI-Powered Driver Monitoring System            |
  |       Powered by MediaPipe FaceMesh                  |
  |                                                      |
  +======================================================+
    """
    print(banner)


def initialize_camera(camera_index=0):
    """
    Initialize the video capture device.

    Args:
        camera_index: Camera device index.

    Returns:
        cv2.VideoCapture object.
    """
    print(f"\n  [*] Opening camera {camera_index}...")
    cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        print(f"  [!] ERROR: Cannot open camera {camera_index}")
        print("     Please check your webcam connection.")
        sys.exit(1)

    # Set resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    # Get actual resolution
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  [+] Camera opened: {actual_w}x{actual_h}")

    return cap


def main():
    """Main application loop."""
    print_banner()

    # -- Setup -------------------------------------------------------
    print("  [*] Initializing DRIVESAFEAI...\n")

    # Create required directories
    create_directories()

    # Generate alert sound if needed
    generate_alert_sound()

    # Initialize all components
    face_detector = FaceDetector()
    drowsiness_analyzer = DrowsinessAnalyzer()
    yawn_analyzer = YawnAnalyzer()
    distraction_analyzer = DistractionAnalyzer()
    alert_manager = AlertManager()
    dashboard = Dashboard()

    # Initialize camera
    camera_index = config.CAMERA_INDEX
    cap = initialize_camera(camera_index)

    print("\n  [+] DRIVESAFEAI is running!")
    print("  Press 'Q' to quit | 'R' to reset | 'C' to switch camera\n")

    # FPS tracking
    fps_start_time = time.time()
    fps_frame_count = 0
    current_fps = 0.0

    # -- Main Loop ---------------------------------------------------
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("  [!] Failed to grab frame. Retrying...")
                time.sleep(0.1)
                continue

            # Flip horizontally for mirror effect
            frame = cv2.flip(frame, 1)

            # -- Face Detection (MediaPipe) --------------------------
            results = face_detector.process_frame(frame)

            # Default results (no face detected)
            drowsiness_result = {
                "ear": 0.0, "is_drowsy": False, "closed_frames": 0,
                "blink_count": drowsiness_analyzer.blink_counter,
                "drowsy_alerts": drowsiness_analyzer.drowsy_alerts,
            }
            yawn_result = {
                "mar": 0.0, "is_yawning": False, "yawn_frames": 0,
                "yawn_count": yawn_analyzer.yawn_count,
            }
            distraction_result = {
                "yaw": 0.0, "pitch": 0.0, "roll": 0.0,
                "is_distracted": False, "distracted_frames": 0,
                "distraction_alerts": distraction_analyzer.distraction_alerts,
                "direction": "No Face", "nose_point": (0, 0),
                "rotation_vector": None, "translation_vector": None,
            }

            face_detected = False

            if results.face_landmarks:
                face_landmarks = results.face_landmarks[0]
                face_detected = True

                # Draw subtle face mesh
                face_detector.draw_face_mesh(frame, face_landmarks)

                # -- Eye Analysis (Drowsiness) -----------------------
                left_eye, right_eye = face_detector.get_eye_landmarks(
                    face_landmarks, frame.shape
                )
                drowsiness_result = drowsiness_analyzer.analyze(
                    left_eye, right_eye)

                # Draw eye contours
                eye_color = config.COLOR_DANGER if drowsiness_result["is_drowsy"] else config.COLOR_SAFE
                face_detector.draw_landmarks_on_frame(
                    frame, face_landmarks, config.LEFT_EYE, eye_color
                )
                face_detector.draw_landmarks_on_frame(
                    frame, face_landmarks, config.RIGHT_EYE, eye_color
                )

                # -- Mouth / Yawn Analysis ---------------------------
                mouth = face_detector.get_mouth_landmarks(
                    face_landmarks, frame.shape
                )
                yawn_result = yawn_analyzer.analyze(mouth)

                # Draw mouth contour
                mouth_color = config.COLOR_WARNING if yawn_result["is_yawning"] else config.COLOR_SAFE
                face_detector.draw_landmarks_on_frame(
                    frame, face_landmarks, config.MOUTH_LANDMARKS, mouth_color
                )

                # -- Head Pose / Distraction Analysis ----------------
                head_points = face_detector.get_head_pose_landmarks(
                    face_landmarks, frame.shape
                )
                eyes_closed = drowsiness_result["ear"] < config.EAR_THRESHOLD
                distraction_result = distraction_analyzer.analyze(
                    head_points, frame.shape, eyes_closed=eyes_closed
                )

                # Draw pose axes
                if distraction_result["rotation_vector"] is not None:
                    distraction_analyzer.draw_pose_axis(
                        frame,
                        distraction_result["rotation_vector"],
                        distraction_result["translation_vector"],
                        distraction_result["nose_point"],
                    )

            if not face_detected:
                # No face -- draw warning
                h, w = frame.shape[:2]
                cv2.putText(frame, "NO FACE DETECTED",
                            (w // 2 - 150, h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            config.COLOR_WARNING, 2, cv2.LINE_AA)

            # -- Alerts ----------------------------------------------
            alerts = alert_manager.get_active_alerts(
                drowsiness_result, yawn_result, distraction_result
            )
            status = alert_manager.get_overall_status(alerts)

            # -- HUD Dashboard --------------------------------------
            frame = dashboard.render(
                frame, drowsiness_result, yawn_result,
                distraction_result, alerts, status
            )

            # -- FPS Counter ----------------------------------------
            fps_frame_count += 1
            elapsed = time.time() - fps_start_time
            if elapsed >= 1.0:
                current_fps = fps_frame_count / elapsed
                fps_frame_count = 0
                fps_start_time = time.time()

            cv2.putText(frame, f"FPS: {current_fps:.0f}",
                        (frame.shape[1] - 100, frame.shape[0] - 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (150, 150, 150), 1, cv2.LINE_AA)

            # -- Display --------------------------------------------
            cv2.imshow("DRIVESAFEAI: Driver Detection Project", frame)

            # -- Keyboard Input -------------------------------------
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == ord('Q'):
                print("\n  [*] Shutting down DRIVESAFEAI...")
                break

            elif key == ord('r') or key == ord('R'):
                drowsiness_analyzer.reset()
                yawn_analyzer.reset()
                distraction_analyzer.reset()
                dashboard.start_time = time.time()
                print("  [*] Counters reset!")

            elif key == ord('c') or key == ord('C'):
                # Cycle camera
                cap.release()
                camera_index = (camera_index + 1) % 3
                print(f"  [*] Switching to camera {camera_index}...")
                cap = initialize_camera(camera_index)

    except KeyboardInterrupt:
        print("\n  [*] Interrupted. Shutting down...")

    finally:
        # -- Cleanup -------------------------------------------------
        cap.release()
        cv2.destroyAllWindows()
        face_detector.close()

        # Print session summary
        print("\n" + "=" * 50)
        print("  SESSION SUMMARY")
        print("=" * 50)
        print(f"  Total Blinks:           {drowsiness_analyzer.blink_counter}")
        print(f"  Total Yawns:            {yawn_analyzer.yawn_count}")
        print(f"  Drowsiness Alerts:      {drowsiness_analyzer.drowsy_alerts}")
        print(
            f"  Distraction Alerts:     {
                distraction_analyzer.distraction_alerts}")
        print(f"  Total Alert Events:     {len(alert_manager.alert_log)}")
        print("=" * 50)
        print("  DRIVESAFEAI terminated cleanly.\n")


if __name__ == "__main__":
    main()
