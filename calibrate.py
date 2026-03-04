#!/usr/bin/env python3
"""
Chessboard Camera Calibration Visualizer

Processes a chessboard calibration video to:
  - Detect and overlay corner positions on each frame
  - Compute camera intrinsics (fx, fy, cx, cy) and distortion coefficients
  - Show a side-by-side undistorted view once calibration converges
  - Plot per-frame reprojection error as a bar chart

Usage:
  python calibrate.py video.mp4
  python calibrate.py video1.mp4 video2.mp4          # combine multiple videos
  python calibrate.py video.mp4 --board-cols 9 --board-rows 6 --square-size 25
  python calibrate.py video.mp4 --frame-skip 15 --min-frames 20
  python calibrate.py --config config.json

Controls:
  SPACE  Pause / resume playback
  S      Save current calibration results to JSON
  Q/ESC  Quit (auto-saves if calibrated)
"""

import argparse
import io
import json
import math
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # non-interactive backend; must come before pyplot import
import matplotlib.pyplot as plt
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# Layout constants (pixels)
# ──────────────────────────────────────────────────────────────────────────────
PANEL_W    = 640    # width of each video panel
PANEL_H    = 360    # height of each video panel
COVERAGE_H = 80     # full-width X/Y/Size/Skew coverage bars row
CHART_H    = 210    # height of the bottom chart / info row
STATUS_H   = 28     # thin status bar at the very bottom

DISPLAY_W = PANEL_W * 2                                   # 1280
DISPLAY_H = PANEL_H + COVERAGE_H + CHART_H + STATUS_H    # 666

# Dark-theme colour palette  (BGR)
BG_DARK   = (18,  18,  30)
BG_MID    = (28,  28,  48)
C_WHITE   = (230, 230, 230)
C_GRAY    = (140, 140, 160)
C_CYAN    = (200, 180,  60)   # accent
C_GREEN   = ( 80, 210,  80)
C_RED     = ( 80,  80, 210)
C_BLUE    = (220, 140,  60)   # progress bar


# ──────────────────────────────────────────────────────────────────────────────
# Coverage metric helpers  (same algorithm as ROS camera_calibration)
# ──────────────────────────────────────────────────────────────────────────────

def _compute_coverage_params(
    corners: np.ndarray, board_size: tuple, img_size: tuple
) -> tuple[float, float, float, float]:
    """Return (X, Y, size, skew) coverage metrics, all in [0, 1].

    X    – horizontal centre-of-mass position (0=far left, 1=far right)
    Y    – vertical   centre-of-mass position (0=top,      1=bottom)
    size – sqrt(board_area / image_area)
    skew – deviation from a perpendicular (face-on) view
    """
    cols, rows = board_size
    w, h = img_size
    pts = corners[:, 0, :]               # (N, 2)

    up_left    = corners[0,      0]
    up_right   = corners[cols-1, 0]
    down_right = corners[-1,     0]
    down_left  = corners[-cols,  0]

    # Projected board area via cross-product of diagonals
    a = up_right   - up_left
    b = down_right - up_right
    c = down_left  - down_right
    area = abs(float((b + c)[0] * (a + b)[1] - (b + c)[1] * (a + b)[0])) / 2.0
    border = math.sqrt(area)

    p_x = float(np.clip((np.mean(pts[:, 0]) - border / 2) / max(w - border, 1), 0.0, 1.0))
    p_y = float(np.clip((np.mean(pts[:, 1]) - border / 2) / max(h - border, 1), 0.0, 1.0))
    p_size = float(np.clip(math.sqrt(area / (w * h)), 0.0, 1.0))

    def _angle(a, b, c):
        ab, cb = a - b, c - b
        cos_v = np.dot(ab, cb) / max(np.linalg.norm(ab) * np.linalg.norm(cb), 1e-9)
        return math.acos(float(np.clip(cos_v, -1.0, 1.0)))

    p_skew = float(min(1.0, 2.0 * abs(math.pi / 2.0 - _angle(up_left, up_right, down_right))))
    return p_x, p_y, p_size, p_skew


# ──────────────────────────────────────────────────────────────────────────────
# Calibration engine
# ──────────────────────────────────────────────────────────────────────────────
class CalibrationEngine:
    """Manages frame collection, corner detection, and camera calibration."""

    def __init__(self, board_size: tuple, square_size_mm: float,
                 min_frames: int, max_frames: int,
                 blur_threshold: float = 80.0,
                 rational_model: bool = False):
        self.board_size = board_size          # (cols, rows) inner corners
        self.square_size = square_size_mm
        self.min_frames = min_frames
        self.max_frames = max_frames
        self.blur_threshold = blur_threshold  # Laplacian variance; 0 = disabled
        self.rational_model = rational_model  # use k4/k5/k6 terms

        self.obj_points: list = []            # 3-D points (world space)
        self.img_points: list = []            # 2-D points (image space)
        self.per_frame_errors: list = []

        self.camera_matrix = None
        self.dist_coeffs = None
        self.rms: float | None = None
        self.img_size: tuple | None = None
        self.is_calibrated = False

        # Quality tracking
        self.blurry_skipped: int = 0          # frames skipped due to blur
        self.rejected_frames: int = 0         # outlier frames dropped after calibration

        # Coverage tracking (X, Y, size, skew per collected frame)
        self._all_params: list[tuple] = []
        self.live_params: tuple | None = None  # params for the current displayed frame

        # Build the 3-D template once
        cols, rows = board_size
        objp = np.zeros((cols * rows, 3), np.float32)
        objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
        objp *= square_size_mm
        self._objp = objp

        self._criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001
        )

    # ── properties ────────────────────────────────────────────────────────────

    @property
    def frame_count(self) -> int:
        return len(self.obj_points)

    @property
    def at_max(self) -> bool:
        return self.frame_count >= self.max_frames

    @property
    def ready(self) -> bool:
        return self.frame_count >= self.min_frames

    # ── public API ────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> tuple[bool, np.ndarray | None]:
        """Detect chessboard corners in *frame*. Returns (found, corners)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        flags = (
            cv2.CALIB_CB_ADAPTIVE_THRESH
            | cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_FAST_CHECK
        )
        found, corners = cv2.findChessboardCorners(gray, self.board_size, flags)
        if found:
            corners = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1), self._criteria
            )
        return found, (corners if found else None)

    def update_live_params(self, corners: np.ndarray, img_size: tuple) -> None:
        """Compute and store coverage metrics for the current frame (display only)."""
        self.live_params = _compute_coverage_params(corners, self.board_size, img_size)

    def is_sharp(self, frame: np.ndarray) -> bool:
        """Return True if the frame is sharp enough to use for calibration."""
        if self.blur_threshold <= 0:
            return True
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var()) >= self.blur_threshold

    def add_frame(self, corners: np.ndarray, img_size: tuple) -> None:
        if self.at_max:
            return
        self.obj_points.append(self._objp.copy())
        self.img_points.append(corners)
        if self.img_size is None:
            self.img_size = img_size
        self._all_params.append(_compute_coverage_params(corners, self.board_size, img_size))

    def calibrate(self) -> bool:
        """Run cv2.calibrateCamera with iterative outlier rejection.

        Per-frame error is the true per-frame RMSE (sqrt of mean squared
        corner distance), consistent with the RMS value cv2 reports overall.
        Outlier frames (error > mean + 2·std) are dropped and the solver
        re-runs until convergence (max 5 iterations).
        """
        if not self.ready:
            return False

        flags = cv2.CALIB_RATIONAL_MODEL if self.rational_model else 0
        obj_pts = list(self.obj_points)
        img_pts = list(self.img_points)

        for _ in range(5):
            try:
                rms, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                    obj_pts, img_pts, self.img_size, None, None, flags=flags
                )
            except cv2.error as exc:
                print(f"[WARN] Calibration failed: {exc}")
                return False

            # Per-frame RMSE: sqrt( mean( ||observed - projected||² ) ) per frame
            errors = []
            for objp, imgp, rvec, tvec in zip(obj_pts, img_pts, rvecs, tvecs):
                proj, _ = cv2.projectPoints(objp, rvec, tvec, mtx, dist)
                diff = imgp.reshape(-1, 2) - proj.reshape(-1, 2)
                errors.append(float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))))

            mean_e = float(np.mean(errors))
            std_e  = float(np.std(errors))
            threshold = mean_e + 2.0 * std_e

            keep = [i for i, e in enumerate(errors) if e <= threshold]
            if len(keep) == len(errors):
                break   # no outliers found — converged

            obj_pts = [obj_pts[i] for i in keep]
            img_pts = [img_pts[i] for i in keep]

        # Commit filtered sets back; rejected frames won't be reused
        self.rejected_frames = len(self.obj_points) - len(obj_pts)
        self.obj_points = obj_pts
        self.img_points = img_pts

        self.camera_matrix = mtx
        self.dist_coeffs = dist
        self.rms = float(rms)
        self.per_frame_errors = errors
        self.is_calibrated = True
        return True

    def undistort(self, frame: np.ndarray, alpha: float = 1.0) -> np.ndarray:
        """Undistort *frame*.

        alpha=1.0  keep all original pixels (may show black borders at corners)
        alpha=0.0  crop to only valid pixels (no black, smaller FOV)
        """
        h, w = frame.shape[:2]
        new_mtx, roi = cv2.getOptimalNewCameraMatrix(
            self.camera_matrix, self.dist_coeffs, (w, h), alpha
        )
        dst = cv2.undistort(frame, self.camera_matrix, self.dist_coeffs, None, new_mtx)
        if alpha == 0.0:
            x, y, rw, rh = roi
            dst = dst[y : y + rh, x : x + rw]
        return dst

    def save(self, path: str) -> dict:
        # Compute the optimal new camera matrix (alpha=0: crop to valid pixels)
        w, h = self.img_size
        new_mtx, roi = cv2.getOptimalNewCameraMatrix(
            self.camera_matrix, self.dist_coeffs, (w, h), alpha=0
        )
        data = {
            "camera_matrix":      self.camera_matrix.tolist(),
            "new_camera_matrix":  new_mtx.tolist(),   # use this for undistortion
            "valid_roi":          list(roi),           # crop rect [x, y, w, h]
            "dist_coeffs":        self.dist_coeffs.tolist(),
            "rms_error":          self.rms,
            "image_size":         list(self.img_size),
            "frames_used":        self.frame_count,
            "board_size":         list(self.board_size),
            "square_size_mm":     float(self.square_size),
            "per_frame_errors":   self.per_frame_errors,
        }
        with open(path, "w") as fh:
            json.dump(data, fh, indent=2)
        return data


# ──────────────────────────────────────────────────────────────────────────────
# Rendering helpers
# ──────────────────────────────────────────────────────────────────────────────

def _render_chart(errors: list, rms: float | None,
                  width: int, height: int) -> np.ndarray:
    """Return a BGR numpy image of the reprojection-error bar chart.

    Colours:  green < 0.5 px  |  yellow 0.5–1.0 px  |  red > 1.0 px
    """
    dpi = 100
    fig, ax = plt.subplots(figsize=(width / dpi, height / dpi), dpi=dpi)
    fig.patch.set_facecolor("#111126")
    ax.set_facecolor("#191932")

    if errors:
        colors = [
            "#e05252" if e > 1.0 else ("#f5c342" if e > 0.5 else "#5cb85c")
            for e in errors
        ]
        ax.bar(range(len(errors)), errors, color=colors, edgecolor="none", width=0.85)

        mean_e = float(np.mean(errors))
        std_e  = float(np.std(errors))
        reject_thresh = mean_e + 2.0 * std_e

        if rms is not None:
            ax.axhline(rms, color="#7db8f7", linewidth=1.3, linestyle="--",
                       label=f"Overall RMS  {rms:.3f} px")
        ax.axhline(reject_thresh, color="#e0903a", linewidth=1.0, linestyle=":",
                   label=f"Reject threshold  {reject_thresh:.3f} px")
        ax.legend(fontsize=7, facecolor="#111126", labelcolor="white",
                  edgecolor="#333366", framealpha=0.85)
        ax.set_ylim(bottom=0)
    else:
        ax.text(
            0.5, 0.5, "Collecting calibration frames…",
            transform=ax.transAxes, ha="center", va="center",
            color="#888899", fontsize=9,
        )

    ax.set_title("Per-Frame Reprojection Error", color="white", fontsize=9, pad=4)
    ax.set_xlabel("Frame #",        color="#aaaacc", fontsize=7.5)
    ax.set_ylabel("Error  (px)",    color="#aaaacc", fontsize=7.5)
    ax.tick_params(colors="#aaaacc", labelsize=7)
    for spine in ax.spines.values():
        spine.set_edgecolor("#2a2a5a")
    ax.grid(True, color="#2a2a5a", linewidth=0.6, alpha=0.9)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.05,
                facecolor="#111126", edgecolor="none")
    plt.close(fig)
    buf.seek(0)
    img = np.frombuffer(buf.read(), np.uint8)
    buf.close()
    return cv2.resize(cv2.imdecode(img, cv2.IMREAD_COLOR), (width, height))


def _render_info_panel(engine: CalibrationEngine,
                        width: int, height: int) -> np.ndarray:
    """Return a BGR numpy image with calibration parameters."""
    panel = np.full((height, width, 3), BG_MID, dtype=np.uint8)
    lh = 21  # line height

    def put(text, x, y, color=C_WHITE, scale=0.43, thick=1):
        cv2.putText(panel, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thick, cv2.LINE_AA)

    y = 20
    put("CALIBRATION RESULTS", 12, y, C_CYAN, 0.50, 1)
    cv2.line(panel, (12, y + 6), (width - 12, y + 6), (55, 55, 95), 1)
    y += lh + 4

    if not engine.is_calibrated:
        pct = engine.frame_count / max(engine.min_frames, 1)
        bar_w = int((width - 24) * min(pct, 1.0))
        put(f"Frames collected:  {engine.frame_count} / {engine.min_frames}", 12, y, C_GRAY)
        y += lh
        # progress bar
        cv2.rectangle(panel, (12, y), (width - 12, y + 9), (35, 35, 65), -1)
        if bar_w > 0:
            cv2.rectangle(panel, (12, y), (12 + bar_w, y + 9), C_BLUE, -1)
        y += lh
        if engine.blurry_skipped:
            put(f"Blurry skipped:    {engine.blurry_skipped}", 12, y, (100, 100, 180))
            y += lh
        put("Waiting for more frames…", 12, y, (90, 90, 140))
    else:
        mtx  = engine.camera_matrix
        dist = engine.dist_coeffs.flatten()
        rms_color = C_GREEN if engine.rms < 1.0 else C_RED
        put(f"RMS Error:    {engine.rms:.4f} px", 12, y, rms_color, 0.45)
        y += lh
        frames_info = f"{engine.frame_count}"
        if engine.rejected_frames:
            frames_info += f"  ({engine.rejected_frames} outliers removed)"
        put(f"Frames used:  {frames_info}", 12, y, C_GRAY)
        y += lh
        if engine.blurry_skipped:
            put(f"Blurry skip:  {engine.blurry_skipped}", 12, y, C_GRAY)
            y += lh
        y += 3

        put("Intrinsics", 12, y, C_CYAN, 0.44)
        y += lh
        put(f"  fx = {mtx[0, 0]:9.3f}    fy = {mtx[1, 1]:9.3f}", 12, y)
        y += lh
        put(f"  cx = {mtx[0, 2]:9.3f}    cy = {mtx[1, 2]:9.3f}", 12, y)
        y += lh + 3

        put("Distortion Coefficients", 12, y, C_CYAN, 0.44)
        y += lh
        put(f"  k1 = {dist[0]:+.5f}    k2 = {dist[1]:+.5f}", 12, y)
        y += lh
        put(f"  p1 = {dist[2]:+.5f}    p2 = {dist[3]:+.5f}", 12, y)
        if len(dist) > 4:
            y += lh
            put(f"  k3 = {dist[4]:+.5f}", 12, y)

    return panel


def _render_coverage_row(engine: CalibrationEngine,
                          width: int, height: int) -> np.ndarray:
    """Full-width row with X / Y / Size / Skew coverage bars.

    Layout per cell (stacked, no horizontal crowding):
      ┌─────────────────────────────────┐
      │            LABEL                │  ← centred, top
      │  [░░░░████████████░░░░░░░░░░░]  │  ← bar, full cell width - padding
      │          0.18 – 0.76            │  ← centred value, bottom
      └─────────────────────────────────┘
    """
    row = np.full((height, width, 3), BG_MID, dtype=np.uint8)
    cv2.line(row, (0, 0),        (width, 0),        (45, 45, 75), 1)
    cv2.line(row, (0, height-1), (width, height-1), (45, 45, 75), 1)

    if not engine._all_params:
        msg = "Coverage bars appear once corners are detected"
        (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(row, msg, ((width - tw) // 2, height // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_GRAY, 1, cv2.LINE_AA)
        return row

    pa = np.array(engine._all_params)          # (N, 4)
    bars = [
        ("X",    float(pa[:,0].min()), float(pa[:,0].max()), 0, True),
        ("Y",    float(pa[:,1].min()), float(pa[:,1].max()), 1, True),
        ("Size", 0.0,                  float(pa[:,2].max()), 2, False),
        ("Skew", 0.0,                  float(pa[:,3].max()), 3, False),
    ]

    cell_w  = width // 4
    h_pad   = 14        # horizontal padding inside each cell
    bar_h   = 14        # bar thickness

    # Vertical positions (stacked: label → bar → value)
    lbl_y = 16
    bar_y = lbl_y + 6           # top of bar
    val_y = bar_y + bar_h + 13  # baseline of value text

    for i, (label, lo, hi, live_idx, needs_spread) in enumerate(bars):
        cx   = i * cell_w
        bx0  = cx + h_pad
        bx1  = cx + cell_w - h_pad
        blen = max(bx1 - bx0, 1)

        quality = (hi - lo) if needs_spread else hi
        fill_col = (
            (55, 190, 55)   if quality > 0.65 else
            (40, 185, 215)  if quality > 0.35 else
            (75, 75, 210)
        )

        # ── Label (centred) ──────────────────────────────────────────────────
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.putText(row, label, (cx + (cell_w - tw) // 2, lbl_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, C_WHITE, 1, cv2.LINE_AA)

        # ── Bar ──────────────────────────────────────────────────────────────
        cv2.rectangle(row, (bx0, bar_y), (bx1, bar_y + bar_h), (30, 30, 55), -1)

        fx0 = bx0 + int(lo * blen)
        fx1 = bx0 + int(hi * blen)
        if fx1 > fx0:
            cv2.rectangle(row, (fx0, bar_y + 2), (fx1, bar_y + bar_h - 2), fill_col, -1)

        # Live-frame tick (white vertical line)
        if engine.live_params is not None:
            mx = bx0 + int(engine.live_params[live_idx] * blen)
            cv2.line(row, (mx, bar_y - 2), (mx, bar_y + bar_h + 2), (230, 230, 230), 2)

        # ── Value text (centred) ─────────────────────────────────────────────
        val_txt = f"{lo:.2f} – {hi:.2f}" if needs_spread else f"{hi:.2f}"
        (tw, _), _ = cv2.getTextSize(val_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.37, 1)
        cv2.putText(row, val_txt, (cx + (cell_w - tw) // 2, val_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, C_GRAY, 1, cv2.LINE_AA)

        # Cell separator
        if i < 3:
            cv2.line(row, (cx + cell_w, 4), (cx + cell_w, height - 4), (50, 50, 80), 1)

    return row


def _compose_display(
    frame:        np.ndarray,
    engine:       CalibrationEngine,
    chart_img:    np.ndarray,
    corners:      np.ndarray | None,
    found:        bool,
    blurry:       bool,
    frame_idx:    int,
    total_frames: int,
    vid_label:    str = "",
) -> np.ndarray:
    """Composite all panels into a single display image."""
    h, w = frame.shape[:2]

    # ── Left panel: original frame + detected corners ─────────────────────────
    left_src = frame.copy()
    if found and corners is not None:
        cv2.drawChessboardCorners(left_src, engine.board_size, corners, True)
    left = cv2.resize(left_src, (PANEL_W, PANEL_H))

    # badge
    if blurry:
        badge_txt = f"BLURRY — SKIPPED  ({engine.frame_count} frames)"
        badge_col = (50, 180, 220)
    elif found:
        badge_txt = f"DETECTED  ({engine.frame_count} frames collected)"
        badge_col = (50, 200, 50)
    else:
        badge_txt = "SEARCHING…"
        badge_col = (80, 80, 200)
    cv2.rectangle(left, (0, 0), (PANEL_W, 26), (0, 0, 0), -1)
    cv2.putText(left, badge_txt, (8, 17), cv2.FONT_HERSHEY_SIMPLEX,
                0.46, badge_col, 1, cv2.LINE_AA)

    # video seek bar
    seek_x = int(PANEL_W * frame_idx / max(total_frames, 1))
    cv2.rectangle(left, (0, PANEL_H - 4), (PANEL_W, PANEL_H), (30, 30, 60), -1)
    cv2.rectangle(left, (0, PANEL_H - 4), (seek_x, PANEL_H), C_BLUE, -1)

    # ── Right panel: undistorted view or placeholder ───────────────────────────
    if engine.is_calibrated:
        right_src = engine.undistort(frame, alpha=1.0)   # full frame; black = no data
        right = cv2.resize(right_src, (PANEL_W, PANEL_H))
        cv2.rectangle(right, (0, 0), (PANEL_W, 26), (0, 0, 0), -1)
        cv2.putText(right, f"UNDISTORTED   RMS = {engine.rms:.3f} px",
                    (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (80, 220, 80), 1,
                    cv2.LINE_AA)
    else:
        right = np.full((PANEL_H, PANEL_W, 3), BG_DARK, dtype=np.uint8)
        needed = max(0, engine.min_frames - engine.frame_count)
        for i, msg in enumerate([
            "Undistorted View",
            f"Collect {needed} more frame(s) to calibrate",
        ]):
            (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            cv2.putText(right, msg, ((PANEL_W - tw) // 2, PANEL_H // 2 - 10 + i * 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (90, 90, 150), 1, cv2.LINE_AA)

    # ── Bottom row: info panel + chart ─────────────────────────────────────────
    info  = _render_info_panel(engine, PANEL_W, CHART_H)
    chart = cv2.resize(chart_img, (PANEL_W, CHART_H))

    # ── Thin status bar ────────────────────────────────────────────────────────
    status = np.full((STATUS_H, DISPLAY_W, 3), (10, 10, 20), dtype=np.uint8)
    label_str = f"{vid_label}  |  " if vid_label else ""
    cv2.putText(
        status,
        f"{label_str}Frame {frame_idx}/{total_frames}  |  "
        f"Board {engine.board_size[0]}×{engine.board_size[1]}  |  "
        "SPACE=pause   S=save   Q=quit",
        (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (110, 110, 155), 1, cv2.LINE_AA,
    )

    coverage = _render_coverage_row(engine, DISPLAY_W, COVERAGE_H)

    return np.vstack([
        np.hstack([left, right]),
        coverage,
        np.hstack([info, chart]),
        status,
    ])


# ──────────────────────────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────────────────────────

def _process_video(
    video_path:  str,
    vid_label:   str,          # e.g. "Video 1/2"
    engine:      "CalibrationEngine",
    chart_cache: list,         # mutable [img] so callee can update it
    win:         str,
    frame_skip:  int,
    output_path: str,
    prev_n:      list,         # mutable [int]
) -> bool:
    """Process one video file, adding frames to *engine*.

    Returns False if the user quit early (Q/ESC), True otherwise.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return True

    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\n{vid_label}: {Path(video_path).name}  ({total} frames @ {fps:.1f} fps)")

    frame_idx    = 0
    paused       = False
    last_corners = None
    last_found   = False
    last_blurry  = False
    current_frm  = None
    quit_early   = False

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print(f"  {vid_label}: end of video.")
                break

            frame_idx += 1
            h, w = frame.shape[:2]

            found, corners = engine.detect(frame)
            last_found   = found
            last_corners = corners
            last_blurry  = False

            if found:
                engine.update_live_params(corners, (w, h))

            if found and (frame_idx % frame_skip == 0) and not engine.at_max:
                if engine.is_sharp(frame):
                    engine.add_frame(corners, (w, h))
                    if engine.ready and engine.calibrate():
                        chart_cache[0] = _render_chart(
                            engine.per_frame_errors, engine.rms, PANEL_W, CHART_H
                        )
                        if engine.frame_count != prev_n[0]:
                            print(f"  Calibrated  frames={engine.frame_count:3d}  "
                                  f"rejected={engine.rejected_frames}  "
                                  f"RMS={engine.rms:.4f} px")
                            prev_n[0] = engine.frame_count
                else:
                    engine.blurry_skipped += 1
                    last_blurry = True

            current_frm = frame

        if current_frm is None:
            if cv2.waitKey(30) & 0xFF in (ord("q"), 27):
                quit_early = True
                break
            continue

        # Inject the video label into the status bar via display
        display = _compose_display(
            current_frm, engine, chart_cache[0],
            last_corners, last_found, last_blurry,
            frame_idx, total, vid_label,
        )
        cv2.imshow(win, display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            quit_early = True
            break
        elif key == ord(" "):
            paused = not paused
            print("Paused." if paused else "Resumed.")
        elif key == ord("s"):
            if engine.is_calibrated:
                engine.save(output_path)
                print(f"Saved → {output_path}")
            else:
                print("Not yet calibrated.")

    cap.release()
    return not quit_early


def run(config: dict) -> None:
    # ── collect all video paths ───────────────────────────────────────────────
    video_paths: list[str] = []
    if config.get("videos"):                        # list in config
        video_paths = list(config["videos"])
    elif config.get("video_path"):                  # single path in config
        video_paths = [config["video_path"]]
    if not video_paths:
        print("[ERROR] No video paths specified.")
        sys.exit(1)

    board_size     = tuple(config["board_size"])
    square_size    = float(config.get("square_size", 25.0))
    frame_skip     = int(config.get("frame_skip", 30))
    min_frames     = int(config.get("min_frames", 15))
    max_frames     = int(config.get("max_frames", 50))
    blur_threshold = float(config.get("blur_threshold", 80.0))
    rational_model = bool(config.get("rational_model", False))
    output_path    = config.get(
        "output_path",
        str(Path(video_paths[0]).stem) + "_calibration.json",
    )

    print(f"Videos  : {len(video_paths)}")
    for i, vp in enumerate(video_paths, 1):
        print(f"  [{i}] {Path(vp).name}")
    print(f"Board   : {board_size[0]}×{board_size[1]} inner corners, "
          f"{square_size:.1f} mm squares")
    print(f"Sampling: every {frame_skip} frames  "
          f"(need {min_frames}, max {max_frames})")
    print(f"Blur threshold: {blur_threshold}  |  "
          f"Rational model: {'yes' if rational_model else 'no'}")
    print("\nControls: SPACE=pause  S=save  Q/ESC=quit\n")

    engine = CalibrationEngine(board_size, square_size, min_frames, max_frames,
                               blur_threshold=blur_threshold,
                               rational_model=rational_model)
    chart_cache = [_render_chart([], None, PANEL_W, CHART_H)]  # mutable wrapper
    prev_n      = [0]

    win = "Chessboard Calibration Visualizer"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, DISPLAY_W, DISPLAY_H)

    n = len(video_paths)
    for i, vp in enumerate(video_paths, 1):
        if engine.at_max:
            print(f"Max frames reached — skipping remaining video(s).")
            break
        ok = _process_video(
            vp, f"Video {i}/{n}", engine, chart_cache, win,
            frame_skip, output_path, prev_n,
        )
        if not ok:
            break

    cv2.destroyAllWindows()

    # Auto-save on exit
    if engine.is_calibrated:
        engine.save(output_path)
        mtx = engine.camera_matrix
        print(f"\n{'─'*52}")
        print(f"  CALIBRATION COMPLETE")
        print(f"  Output  : {output_path}")
        print(f"  RMS     : {engine.rms:.4f} px")
        print(f"  fx={mtx[0,0]:.2f}  fy={mtx[1,1]:.2f}  "
              f"cx={mtx[0,2]:.2f}  cy={mtx[1,2]:.2f}")
        dist = engine.dist_coeffs.flatten()
        print(f"  k1={dist[0]:+.5f}  k2={dist[1]:+.5f}  "
              f"p1={dist[2]:+.5f}  p2={dist[3]:+.5f}")
        print(f"{'─'*52}")
    else:
        print(f"\nCalibration incomplete: "
              f"{engine.frame_count}/{min_frames} frames collected.")


# ──────────────────────────────────────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chessboard Camera Calibration Visualizer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python calibrate.py video.mp4\n"
            "  python calibrate.py video1.mp4 video2.mp4\n"
            "  python calibrate.py video.mp4 --board-cols 9 --board-rows 6\n"
            "  python calibrate.py video.mp4 --square-size 30 --frame-skip 20\n"
            "  python calibrate.py --config config.json\n"
        ),
    )
    parser.add_argument("videos",        nargs="*",       help="One or more calibration video paths")
    parser.add_argument("--config",      default="config.json", metavar="FILE",
                        help="JSON config file (default: config.json)")
    parser.add_argument("--board-cols",  type=int,        metavar="N",
                        help="Inner corner columns on the chessboard (default: 9)")
    parser.add_argument("--board-rows",  type=int,        metavar="N",
                        help="Inner corner rows on the chessboard (default: 6)")
    parser.add_argument("--square-size", type=float,      metavar="MM",
                        help="Physical size of one square in mm (default: 25.0)")
    parser.add_argument("--frame-skip",  type=int,        metavar="N",
                        help="Collect one frame every N frames (default: 30)")
    parser.add_argument("--min-frames",  type=int,        metavar="N",
                        help="Minimum frames needed to calibrate (default: 15)")
    parser.add_argument("--max-frames",  type=int,        metavar="N",
                        help="Stop collecting after N frames (default: 50)")
    parser.add_argument("--output",          metavar="FILE",
                        help="Output JSON path (default: <video>_calibration.json)")
    parser.add_argument("--blur-threshold",  type=float, metavar="V",
                        help="Laplacian variance threshold for blur rejection "
                             "(default: 80.0; set 0 to disable)")
    parser.add_argument("--rational-model",  action="store_true",
                        help="Use rational distortion model (k4/k5/k6) — "
                             "helps for high-distortion lenses")
    args = parser.parse_args()

    # Load base config (file may not exist)
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as fh:
            config = json.load(fh)
    else:
        config = {
            "video_path":  "",
            "board_size":  [9, 6],
            "square_size": 25.0,
            "frame_skip":  30,
            "min_frames":  15,
            "max_frames":  50,
        }

    # CLI arguments override config values
    if args.videos:
        if len(args.videos) == 1:
            config["video_path"] = args.videos[0]
            config.pop("videos", None)
        else:
            config["videos"] = args.videos
            config.pop("video_path", None)
    if args.board_cols is not None:
        config.setdefault("board_size", [9, 6])[0] = args.board_cols
    if args.board_rows is not None:
        config.setdefault("board_size", [9, 6])[1] = args.board_rows
    if args.square_size is not None:
        config["square_size"] = args.square_size
    if args.frame_skip is not None:
        config["frame_skip"] = args.frame_skip
    if args.min_frames is not None:
        config["min_frames"] = args.min_frames
    if args.max_frames is not None:
        config["max_frames"] = args.max_frames
    if args.output:
        config["output_path"] = args.output
    if args.blur_threshold is not None:
        config["blur_threshold"] = args.blur_threshold
    if args.rational_model:
        config["rational_model"] = True

    if not config.get("video_path") and not config.get("videos"):
        parser.print_help()
        print("\n[ERROR] No video path specified. Pass one or more video files as "
              "arguments or set 'video_path' / 'videos' in config.json.")
        sys.exit(1)

    run(config)


if __name__ == "__main__":
    main()
