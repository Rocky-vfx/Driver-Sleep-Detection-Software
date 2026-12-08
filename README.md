# Driver-Sleep-Detection-Software
DriveSafeAI: Driver Monitoring System is an AI-powered computer vision application designed to improve road safety by analyzing driver behavior in real time and reducing accidents caused by human error.  Core Functionality: Uses face and eye tracking to monitor driver alertness and provide instant feedback.   
# 🚗 DriveSafeAI — AI-Powered Driver Monitoring System

<p align="center">
  <img src="assets/banner.png" alt="DriveSafeAI Banner" width="800"/>
</p>

> Real-time driver safety monitoring using Computer Vision and AI

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🔍 Overview

**DriveSafeAI** is an intelligent driver monitoring system that uses AI-powered computer vision to detect dangerous driving behaviors in real time. By analyzing facial landmarks, eye movements, and head pose, it provides instant alerts to prevent accidents caused by human error.

## ✨ Key Features

| Feature | Description |
|---------|-------------|
| 😴 **Drowsiness Detection** | Monitors Eye Aspect Ratio (EAR) to detect closed eyes and microsleep |
| 🥱 **Yawn Detection** | Tracks Mouth Aspect Ratio (MAR) to identify yawning |
| 📱 **Distraction Monitoring** | Uses head pose estimation to detect if the driver is looking away |
| ⚠️ **Real-time Alerts** | Visual overlays + audio alarms for unsafe driving behaviors |
| 👁️ **Face & Eye Tracking** | 68-point facial landmark detection using dlib |
| 📊 **Live Dashboard** | Real-time metrics display with status indicators |

## 🛠️ Tech Stack

- **Python 3.8+** — Core language
- **OpenCV** — Video capture & image processing
- **dlib** — Face detection & landmark prediction
- **NumPy** — Numerical computations
- **SciPy** — Distance calculations
- **imutils** — Image processing utilities
- **pygame** — Audio alert playback

## 📁 Project Structure

```
driver detection project/
├── main.py                  # Main entry point
├── config.py                # Configuration & thresholds
├── requirements.txt         # Python dependencies
├── README.md
├── core/
│   ├── __init__.py
│   ├── detector.py          # Face & landmark detection
│   ├── drowsiness.py        # Drowsiness (EAR) analysis
│   ├── distraction.py       # Head pose & distraction analysis
│   ├── yawn.py              # Yawn (MAR) detection
│   └── alert_manager.py     # Alert system (visual + audio)
├── ui/
│   ├── __init__.py
│   └── dashboard.py         # HUD overlay rendering
├── utils/
│   ├── __init__.py
│   └── helpers.py           # Utility functions
├── models/
│   └── (shape_predictor_68_face_landmarks.dat)  # Download separately
├── sounds/
│   └── alert.wav            # Alert sound file
└── assets/
    └── banner.png
```

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone [https://github.com/yourusername/DriveSafeAI.git](https://github.com/yourusername/DriveSafeAI.git)
cd DriveSafeAI
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download the Face Landmark Model
Download `shape_predictor_68_face_landmarks.dat` from [dlib's model zoo](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2), extract it, and place it in the `models/` directory.

### 4. Run the System
```bash
python main.py
```

### 5. Controls
- Press **`q`** to quit
- Press **`r`** to reset counters
- Press **`c`** to toggle camera (if multiple cameras available)

## ⚙️ Configuration

Edit `config.py` to tune thresholds:

```python
EAR_THRESHOLD = 0.25        # Eye closure threshold
MAR_THRESHOLD = 0.75        # Yawn detection threshold
EAR_CONSEC_FRAMES = 15      # Frames before drowsiness alert
HEAD_POSE_THRESHOLD = 30    # Degrees before distraction alert
```

## 📊 How It Works

### Drowsiness Detection (EAR)
The **Eye Aspect Ratio** measures the openness of each eye using 6 landmark points:

```
EAR = (||P2 - P6|| + ||P3 - P5||) / (2 × ||P1 - P4||)
```

When the EAR drops below the threshold for consecutive frames → **DROWSY ALERT** 🚨

### Yawn Detection (MAR)
The **Mouth Aspect Ratio** works similarly, measuring mouth openness:

When the MAR exceeds the threshold → **YAWN WARNING** 🥱

### Distraction Detection (Head Pose)
Using **solvePnP** with 3D model points mapped to 2D facial landmarks, we estimate the driver's head orientation (yaw, pitch, roll). If the head deviates significantly → **DISTRACTION ALERT** 📱

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [dlib](http://dlib.net/) for facial landmark detection
- [OpenCV](https://opencv.org/) for computer vision tools
- [PyImageSearch](https://pyimagesearch.com/) for EAR research

---

<p align="center">
  Made with ❤️ for safer roads
</p>
