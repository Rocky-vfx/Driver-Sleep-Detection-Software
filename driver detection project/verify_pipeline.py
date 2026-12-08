import sys
import os
import cv2
import numpy as np

# Import our modules directly from the project directory
import config
from core import FaceDetector, DrowsinessAnalyzer, DistractionAnalyzer, YawnAnalyzer, AlertManager
from ui import Dashboard

def test_run():
    print("Initializing components...")
    face_detector = FaceDetector()
    drowsiness_analyzer = DrowsinessAnalyzer()
    yawn_analyzer = YawnAnalyzer()
    distraction_analyzer = DistractionAnalyzer()
    alert_manager = AlertManager()
    dashboard = Dashboard()
    print("Initialization successful!")

    # Create a dummy image
    print("Processing a dummy frame...")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Process frame
    results = face_detector.process_frame(frame)
    print("MediaPipe FaceMesh processed frame.")
    
    # Default outputs when no face detected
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
    
    alerts = alert_manager.get_active_alerts(
        drowsiness_result, yawn_result, distraction_result
    )
    status = alert_manager.get_overall_status(alerts)
    
    # Render dashboard
    frame = dashboard.render(
        frame, drowsiness_result, yawn_result,
        distraction_result, alerts, status
    )
    print("Dashboard render successful!")
    print("All components verified successfully without exceptions!")

if __name__ == "__main__":
    test_run()
