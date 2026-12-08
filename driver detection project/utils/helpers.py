"""
DRIVESAFEAI Helper Utilities
============================
Miscellaneous helper functions for the DRIVESAFEAI system.
"""

import cv2
import os
import numpy as np


def resize_frame(frame, width=None, height=None):
    """
    Resize a frame while maintaining aspect ratio.

    Args:
        frame: BGR image.
        width: Target width (optional).
        height: Target height (optional).

    Returns:
        Resized frame.
    """
    h, w = frame.shape[:2]

    if width is None and height is None:
        return frame

    if width is not None and height is not None:
        return cv2.resize(frame, (width, height))

    if width is not None:
        ratio = width / w
        new_h = int(h * ratio)
        return cv2.resize(frame, (width, new_h))

    ratio = height / h
    new_w = int(w * ratio)
    return cv2.resize(frame, (new_w, height))


def create_directories():
    """Create required project directories if they don't exist."""
    directories = ["models", "sounds", "assets"]
    for d in directories:
        os.makedirs(d, exist_ok=True)


def generate_alert_sound(filepath="sounds/alert.wav"):
    """
    Generate a simple alert beep WAV file if one doesn't exist.

    Creates a dual-tone alarm sound using pure numpy — no external
    audio libraries needed for generation.

    Args:
        filepath: Path to save the WAV file.
    """
    if os.path.isfile(filepath):
        return

    import struct
    import wave

    # Audio parameters
    sample_rate = 44100
    duration = 0.8  # seconds
    num_samples = int(sample_rate * duration)

    # Generate a dual-tone alarm (800 Hz + 1200 Hz with envelope)
    t = np.linspace(0, duration, num_samples, endpoint=False)

    # Tone 1: 800 Hz
    tone1 = np.sin(2 * np.pi * 800 * t)

    # Tone 2: 1200 Hz
    tone2 = np.sin(2 * np.pi * 1200 * t)

    # Mix tones
    signal = 0.6 * tone1 + 0.4 * tone2

    # Apply pulsing envelope (3 rapid beeps)
    num_beeps = 3
    beep_duration = duration / (num_beeps * 2)
    envelope = np.zeros(num_samples)
    for i in range(num_beeps):
        start = int(i * 2 * beep_duration * sample_rate)
        end = int((i * 2 + 1) * beep_duration * sample_rate)
        end = min(end, num_samples)
        # Smooth attack/decay
        beep_len = end - start
        attack = np.linspace(0, 1, min(500, beep_len // 2))
        decay = np.linspace(1, 0, min(500, beep_len // 2))
        mid = np.ones(beep_len - len(attack) - len(decay))
        envelope[start:end] = np.concatenate([attack, mid, decay])

    signal *= envelope

    # Normalize and convert to 16-bit PCM
    max_val = np.max(np.abs(signal))
    if max_val > 0:
        signal = signal / max_val
    signal = (signal * 32767).astype(np.int16)

    # Write WAV file
    os.makedirs(os.path.dirname(filepath) if os.path.dirname(
        filepath) else ".", exist_ok=True)
    with wave.open(filepath, 'w') as wav_file:
        wav_file.setnchannels(1)          # Mono
        wav_file.setsampwidth(2)          # 16-bit
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(signal.tobytes())

    print(f"  [+] Alert sound generated: {filepath}")
