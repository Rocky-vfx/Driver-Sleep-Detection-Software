"""
DRIVESAFEAI: Driver Detection Project
======================================
Renders a professional-looking heads-up display on the video feed,
showing real-time metrics, status indicators, and alert banners.
"""

import cv2
import numpy as np
import time

import config


class Dashboard:
    """Renders HUD overlays on the video frame."""

    def __init__(self):
        """Initialize dashboard state."""
        self.start_time = time.time()
        self._alert_flash_state = False
        self._last_flash_time = 0.0
        self._flash_interval = 0.25

    def render(self, frame, drowsiness, yawn, distraction, alerts, status):
        """
        Render the full HUD on the given frame.

        Args:
            frame: BGR image to draw on.
            drowsiness: Dict from DrowsinessAnalyzer.
            yawn: Dict from YawnAnalyzer.
            distraction: Dict from DistractionAnalyzer.
            alerts: List of active alert tuples.
            status: Tuple of (status_text, status_color).

        Returns:
            Frame with HUD overlay.
        """
        h, w = frame.shape[:2]

        # Draw components
        self._draw_top_bar(frame, w, status)
        self._draw_side_panel(frame, h, w, drowsiness, yawn, distraction)
        self._draw_alert_banners(frame, h, w, alerts)
        self._draw_bottom_bar(frame, h, w, drowsiness)
        self._draw_ear_gauge(frame, h, drowsiness)

        return frame

    def _draw_top_bar(self, frame, w, status):
        """Draw the top status bar with branding and overall status."""
        bar_height = 50
        overlay = frame.copy()

        # Dark gradient bar
        cv2.rectangle(overlay, (0, 0), (w, bar_height),
                      config.COLOR_BG_DARK, -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

        # Brand name
        cv2.putText(frame, "DRIVESAFEAI", (15, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    config.COLOR_INFO, 2, cv2.LINE_AA)

        # Separator dot
        cv2.circle(frame, (165, 28), 3, (100, 100, 100), -1)

        # Subtitle
        cv2.putText(frame, "Driver Detection Project", (180, 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (180, 180, 180), 1, cv2.LINE_AA)

        # Status indicator (right side)
        status_text, status_color = status
        text_size = cv2.getTextSize(status_text, cv2.FONT_HERSHEY_SIMPLEX,
                                    0.7, 2)[0]
        x_pos = w - text_size[0] - 50

        # Status dot
        cv2.circle(frame, (x_pos - 15, 28), 6, status_color, -1)
        cv2.circle(frame, (x_pos - 15, 28), 8, status_color, 1)

        # Status text
        cv2.putText(frame, status_text, (x_pos, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    status_color, 2, cv2.LINE_AA)

        # Bottom border line
        cv2.line(frame, (0, bar_height), (w, bar_height),
                 status_color, 2)

    def _draw_side_panel(self, frame, h, w, drowsiness, yawn, distraction):
        """Draw the right-side metrics panel."""
        panel_w = config.HUD_PANEL_WIDTH
        panel_x = w - panel_w
        panel_y = 60
        panel_h = 320

        # Semi-transparent panel background
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y),
                      (w, panel_y + panel_h),
                      config.COLOR_BG_PANEL, -1)
        cv2.addWeighted(overlay, config.HUD_OPACITY, frame,
                        1 - config.HUD_OPACITY, 0, frame)

        # Panel border
        cv2.rectangle(frame, (panel_x, panel_y),
                      (w, panel_y + panel_h),
                      (60, 60, 70), 1)

        # Panel title
        cv2.putText(frame, "LIVE METRICS", (panel_x + 15, panel_y + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    config.COLOR_INFO, 1, cv2.LINE_AA)
        cv2.line(frame, (panel_x + 15, panel_y + 35),
                 (w - 15, panel_y + 35), (60, 60, 70), 1)

        y_offset = panel_y + 60

        # --- EAR Metric ---
        ear_color = config.COLOR_DANGER if drowsiness["is_drowsy"] else config.COLOR_SAFE
        self._draw_metric(frame,
                          panel_x + 15,
                          y_offset,
                          "EYE (EAR)",
                          f"{drowsiness['ear']:.3f}",
                          ear_color,
                          config.EAR_THRESHOLD,
                          drowsiness['ear'],
                          inverted=True)
        y_offset += 55

        # --- MAR Metric ---
        mar_color = config.COLOR_WARNING if yawn["is_yawning"] else config.COLOR_SAFE
        self._draw_metric(frame,
                          panel_x + 15,
                          y_offset,
                          "MOUTH (MAR)",
                          f"{yawn['mar']:.3f}",
                          mar_color,
                          config.MAR_THRESHOLD,
                          yawn['mar'],
                          inverted=False)
        y_offset += 55

        # --- Head Pose ---
        dist_color = config.COLOR_DANGER if distraction["is_distracted"] else config.COLOR_SAFE
        cv2.putText(frame, "HEAD POSE", (panel_x + 15, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(frame, distraction["direction"],
                    (panel_x + 120, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    dist_color, 1, cv2.LINE_AA)
        y_offset += 22
        cv2.putText(frame,
                    f"Yaw: {distraction['yaw']:+.0f}  Pitch: {distraction['pitch']:+.0f}",
                    (panel_x + 25, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    dist_color, 1, cv2.LINE_AA)
        y_offset += 40

        # --- Counters ---
        cv2.line(frame, (panel_x + 15, y_offset - 15),
                 (w - 15, y_offset - 15), (60, 60, 70), 1)
        cv2.putText(frame, "SESSION STATS", (panel_x + 15, y_offset + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    config.COLOR_INFO, 1, cv2.LINE_AA)
        y_offset += 28

        stats = [
            (f"Blinks: {drowsiness['blink_count']}", config.COLOR_TEXT),
            (f"Yawns: {yawn['yawn_count']}", config.COLOR_TEXT),
            (f"Drowsy Alerts: {drowsiness['drowsy_alerts']}",
             config.COLOR_DANGER if drowsiness['drowsy_alerts'] > 0 else config.COLOR_TEXT),
            (f"Distraction Alerts: {distraction['distraction_alerts']}",
             config.COLOR_DANGER if distraction['distraction_alerts'] > 0 else config.COLOR_TEXT),
        ]

        for text, color in stats:
            cv2.putText(frame, text, (panel_x + 25, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        color, 1, cv2.LINE_AA)
            y_offset += 20

    def _draw_metric(
            self,
            frame,
            x,
            y,
            label,
            value,
            color,
            threshold,
            current,
            inverted=False):
        """Draw a metric with label, value, and mini progress bar."""
        cv2.putText(frame, label, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (150, 150, 150), 1, cv2.LINE_AA)
        cv2.putText(frame, value, (x + 130, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    color, 1, cv2.LINE_AA)

        # Mini progress bar
        bar_x = x
        bar_y = y + 8
        bar_w = 230
        bar_h = 8

        # Background
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x + bar_w, bar_y + bar_h),
                      (50, 50, 60), -1)

        # Fill
        fill_ratio = min(max(current / (threshold * 2), 0.0), 1.0)
        fill_w = int(bar_w * fill_ratio)
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x + fill_w, bar_y + bar_h),
                      color, -1)

        # Threshold marker
        thresh_x = int(bar_x + bar_w * (threshold / (threshold * 2)))
        cv2.line(frame, (thresh_x, bar_y - 2),
                 (thresh_x, bar_y + bar_h + 2),
                 config.COLOR_TEXT, 1)

    def _draw_alert_banners(self, frame, h, w, alerts):
        """Draw flashing alert banners when alerts are active."""
        if not alerts:
            return

        # Flash effect
        current_time = time.time()
        if current_time - self._last_flash_time > self._flash_interval:
            self._alert_flash_state = not self._alert_flash_state
            self._last_flash_time = current_time

        if not self._alert_flash_state:
            return

        banner_y = h // 2 - (len(alerts) * 35)

        for i, (category, message, severity) in enumerate(alerts):
            color = config.COLOR_DANGER if severity == "danger" else config.COLOR_WARNING
            y = banner_y + (i * 70)

            # Banner background
            overlay = frame.copy()
            cv2.rectangle(overlay, (50, y), (w - 50, y + 55), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

            # Border
            cv2.rectangle(frame, (50, y), (w - 50, y + 55), color, 2)

            # Alert icon bar
            cv2.rectangle(frame, (50, y), (58, y + 55), color, -1)

            # Alert text
            text = message.encode('ascii', 'ignore').decode('ascii').strip()
            if not text:
                text = f"{category.upper()} ALERT"
            text_size = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            text_x = (w - text_size[0]) // 2
            cv2.putText(frame, text, (text_x, y + 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        color, 2, cv2.LINE_AA)

    def _draw_bottom_bar(self, frame, h, w, drowsiness):
        """Draw the bottom info bar."""
        bar_height = 35
        bar_y = h - bar_height
        overlay = frame.copy()

        cv2.rectangle(overlay, (0, bar_y), (w, h),
                      config.COLOR_BG_DARK, -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)

        # Runtime
        elapsed = time.time() - self.start_time
        mins = int(elapsed // 60)
        secs = int(elapsed % 60)
        runtime_text = f"Runtime: {mins:02d}:{secs:02d}"
        cv2.putText(frame, runtime_text, (15, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (150, 150, 150), 1, cv2.LINE_AA)

        # Controls hint
        controls = "[Q] Quit  [R] Reset  [C] Camera"
        text_size = cv2.getTextSize(
            controls, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)[0]
        cv2.putText(frame, controls, (w - text_size[0] - 15, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (120, 120, 120), 1, cv2.LINE_AA)

    def _draw_ear_gauge(self, frame, h, drowsiness):
        """Draw a vertical EAR gauge on the left side."""
        gauge_x = 15
        gauge_y = 70
        gauge_w = 20
        gauge_h = 200

        # Background
        overlay = frame.copy()
        cv2.rectangle(overlay, (gauge_x - 5, gauge_y - 20),
                      (gauge_x + gauge_w + 55, gauge_y + gauge_h + 10),
                      config.COLOR_BG_PANEL, -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        # Label
        cv2.putText(frame, "EAR", (gauge_x, gauge_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    config.COLOR_INFO, 1, cv2.LINE_AA)

        # Gauge track
        cv2.rectangle(frame, (gauge_x, gauge_y),
                      (gauge_x + gauge_w, gauge_y + gauge_h),
                      (50, 50, 60), -1)

        # Fill (inverted — high EAR = good)
        ear = drowsiness['ear']
        fill_ratio = min(max(ear / 0.5, 0.0), 1.0)
        fill_h = int(gauge_h * fill_ratio)
        fill_y = gauge_y + gauge_h - fill_h

        # Gradient color from red (bottom) to green (top)
        if ear < config.EAR_THRESHOLD:
            bar_color = config.COLOR_DANGER
        elif ear < config.EAR_THRESHOLD + 0.05:
            bar_color = config.COLOR_WARNING
        else:
            bar_color = config.COLOR_SAFE

        cv2.rectangle(frame, (gauge_x, fill_y),
                      (gauge_x + gauge_w, gauge_y + gauge_h),
                      bar_color, -1)

        # Threshold line
        thresh_y = gauge_y + gauge_h - \
            int(gauge_h * (config.EAR_THRESHOLD / 0.5))
        cv2.line(frame, (gauge_x - 3, thresh_y),
                 (gauge_x + gauge_w + 3, thresh_y),
                 config.COLOR_TEXT, 2)
        cv2.putText(frame,
                    f"{config.EAR_THRESHOLD}",
                    (gauge_x + gauge_w + 5,
                     thresh_y + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.3,
                    config.COLOR_TEXT,
                    1,
                    cv2.LINE_AA)

        # Current value
        cv2.putText(frame, f"{ear:.2f}", (gauge_x, gauge_y + gauge_h + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    bar_color, 1, cv2.LINE_AA)
