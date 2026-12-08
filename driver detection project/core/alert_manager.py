"""
Alert Manager
=============
Manages visual and audio alerts for detected unsafe behaviors.
Uses winsound for audio on Windows (no pygame dependency needed).
"""

import time
import os
import threading
import sys

import config


class AlertManager:
    """Handles alert triggering with cooldowns and audio playback."""

    def __init__(self):
        """Initialize the alert system."""
        self.cooldown = config.ALERT_COOLDOWN_SECONDS
        self.sound_path = config.ALERT_SOUND_PATH

        # Track last alert time per category
        self._last_alert_time = {
            "drowsiness": 0.0,
            "yawn": 0.0,
            "distraction": 0.0,
        }

        # Audio system
        self._audio_initialized = False
        self._init_audio()

        # Alert log
        self.alert_log = []

    def _init_audio(self):
        """Initialize audio alert system."""
        if sys.platform == "win32":
            # Use winsound on Windows — no extra dependencies
            try:
                import winsound
                self._winsound = winsound
                self._audio_initialized = True
                print("  [+] Audio alert system initialized (winsound)")
            except ImportError:
                print("  [!] winsound not available -- audio alerts disabled")
                self._audio_initialized = False
        else:
            # Try pygame as fallback on other platforms
            try:
                import pygame
                pygame.mixer.init()
                if os.path.isfile(self.sound_path):
                    self._alert_sound = pygame.mixer.Sound(self.sound_path)
                    self._audio_initialized = True
                    print("  [+] Audio alert system initialized (pygame)")
                else:
                    print(f"  [!] Alert sound not found: {self.sound_path}")
                    self._audio_initialized = False
            except (ImportError, Exception) as e:
                print(f"  [!] Audio init failed: {e}")
                self._audio_initialized = False

    def trigger_alert(self, category, message="", play_sound=True):
        """
        Trigger an alert if cooldown has elapsed.

        Args:
            category: Alert category ("drowsiness", "yawn", "distraction").
            message: Optional message to log.
            play_sound: Whether to play the alert sound.

        Returns:
            True if alert was triggered, False if still in cooldown.
        """
        current_time = time.time()
        last_time = self._last_alert_time.get(category, 0.0)

        if current_time - last_time < self.cooldown:
            return False

        self._last_alert_time[category] = current_time

        # Log the alert
        self.alert_log.append({
            "time": current_time,
            "category": category,
            "message": message,
        })

        # Play sound in a separate thread to avoid blocking
        if self._audio_initialized and play_sound:
            threading.Thread(target=self._play_sound, daemon=True).start()

        return True

    def _play_sound(self):
        """Play the alert sound (runs in a background thread)."""
        try:
            if sys.platform == "win32":
                sound_path = os.path.abspath(self.sound_path)
                if os.path.isfile(sound_path):
                    self._winsound.PlaySound(
                        sound_path,
                        self._winsound.SND_FILENAME | self._winsound.SND_ASYNC
                    )
                else:
                    # Fallback: system beep
                    self._winsound.Beep(1000, 300)
                    self._winsound.Beep(1200, 300)
            else:
                self._alert_sound.play()
        except Exception:
            pass

    def get_active_alerts(
            self,
            drowsiness_result,
            yawn_result,
            distraction_result):
        """
        Check all analyzers and return a list of active alert messages.

        Args:
            drowsiness_result: Dict from DrowsinessAnalyzer.
            yawn_result: Dict from YawnAnalyzer.
            distraction_result: Dict from DistractionAnalyzer.

        Returns:
            List of (category, message, severity) tuples.
            severity: "warning" or "danger"
        """
        alerts = []

        if drowsiness_result["is_drowsy"]:
            msg = "DROWSINESS DETECTED - Wake up!"
            self.trigger_alert("drowsiness", msg)
            alerts.append(("drowsiness", msg, "danger"))

        if yawn_result["is_yawning"]:
            msg = "YAWNING DETECTED - Stay alert!"
            self.trigger_alert("yawn", msg)
            alerts.append(("yawn", msg, "warning"))

        if distraction_result["is_distracted"]:
            direction = distraction_result.get("direction", "Away")
            msg = f"DISTRACTED - Looking {direction}!"
            # No sound for looking down and looking up
            is_up_down = "Up" in direction or "Down" in direction
            self.trigger_alert("distraction", msg, play_sound=not is_up_down)
            alerts.append(("distraction", msg, "danger"))

        return alerts

    def get_overall_status(self, alerts):
        """
        Determine overall safety status.

        Args:
            alerts: List of active alert tuples.

        Returns:
            Tuple of (status_text, status_color).
        """
        if any(a[2] == "danger" for a in alerts):
            return "DANGER", config.COLOR_DANGER
        elif any(a[2] == "warning" for a in alerts):
            return "WARNING", config.COLOR_WARNING
        else:
            return "SAFE", config.COLOR_SAFE
