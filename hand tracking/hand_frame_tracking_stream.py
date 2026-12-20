"""
Sama persis efek/overlay-nya dengan hand_frame_tracking.py (neon, red-bar
glitch, thermal overlay ke-2, mode TWIST, transparansi, dll), TAPI hasil
videonya di-stream lewat browser (jadi bisa dibuka & dilihat dari HP),
bukan muncul di jendela laptop lewat cv2.imshow.

Karena di HP nggak ada keyboard buat pencet 1/2/t/+/-, kontrolnya
digantikan tombol-tombol di halaman web (lihat di bawah video-nya).

Install tambahan (sekali saja):
    py -3.11 -m pip install flask

Jalankan:
    py -3.11 hand_frame_tracking_stream.py

Lalu di HP, buka browser (Chrome/dll), ketik alamat yang muncul di terminal,
contoh: http://192.168.137.1:5000
(alamat IP-nya akan berbeda di laptopmu -- lihat instruksi di bawah script ini
untuk cara mencari alamat yang benar)
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)
from flask import Flask, Response, jsonify

Point = Tuple[int, int]

# ------------------------------------------------------------------
# GANTI INI kalau kamera bukan webcam laptop (0), tapi DroidCam / IP Webcam
# Contoh DroidCam biasanya index 1 atau 2, atau url http://... untuk IP Webcam
# ------------------------------------------------------------------
CAMERA_SOURCE = 0

# ------------------------------------------------------------------
# EFFECT MODES (sama seperti hand_frame_tracking.py)
# ------------------------------------------------------------------
MODE_NEON = 1        # overlay dasar: pixel warna-warni neon
MODE_RED_GLITCH = 2  # overlay dasar: red bar glitch
MODE_THERMAL = 3     # overlay ke-2: thermal / night-vision

# ------------------------------------------------------------------
# TUNABLES (sama seperti hand_frame_tracking.py)
# ------------------------------------------------------------------
DEFAULT_PIXEL_SIZE = 16     # semakin kecil, semakin kasar/kotak-kotak efeknya
MIN_PIXEL_SIZE = 4
MAX_PIXEL_SIZE = 60
PIXEL_SIZE_STEP = 2

OVERLAY_ALPHA = 0.72        # transparansi overlay tumpukan ke-2 dst (1.0 = solid penuh)
BASE_OVERLAY_ALPHA = 0.88   # transparansi overlay PERTAMA/dasar (mode 1/2)

CAM_REQUESTED_WIDTH = 1920
CAM_REQUESTED_HEIGHT = 1080

# ------------------------------------------------------------------
# MEDIAPIPE HAND LANDMARK INDICES
# ------------------------------------------------------------------
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12

FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [3, 6, 10, 14, 18]
FINGER_MCPS = [2, 5, 9, 13, 17]

_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
if not os.path.exists(_MODEL_PATH):
    raise SystemExit(
        f"File model '{_MODEL_PATH}' tidak ditemukan.\n"
        "Jalankan dulu: py -3.11 download_hand_model.py"
    )

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=_MODEL_PATH),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)
landmarker = HandLandmarker.create_from_options(options)


# ------------------------------------------------------------------
# HAND GEOMETRY HELPERS (persis dari hand_frame_tracking.py)
# ------------------------------------------------------------------
def extended_finger_flags(landmarks_px: Sequence[Point]) -> List[bool]:
    pts = np.array(landmarks_px, dtype="float32")
    wrist = pts[WRIST]

    flags = []
    for tip_idx, pip_idx, mcp_idx in zip(FINGER_TIPS, FINGER_PIPS, FINGER_MCPS):
        dist_tip = np.linalg.norm(pts[tip_idx] - wrist)
        dist_pip = np.linalg.norm(pts[pip_idx] - wrist)
        dist_mcp = np.linalg.norm(pts[mcp_idx] - wrist)
        flags.append(bool(dist_tip > dist_pip > dist_mcp * 0.95))

    return flags


def order_points(pts: Sequence[Point]) -> np.ndarray:
    pts = np.array(pts, dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).flatten()

    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype="float32")


def build_quad_from_tips(
    top_tip0: Point,
    top_tip1: Point,
    bottom_tip0: Point,
    bottom_tip1: Point,
    twist: bool = False,
) -> np.ndarray:
    top_tip0 = np.array(top_tip0, dtype="float32")
    top_tip1 = np.array(top_tip1, dtype="float32")
    bottom_tip0 = np.array(bottom_tip0, dtype="float32")
    bottom_tip1 = np.array(bottom_tip1, dtype="float32")

    if twist:
        return np.array([top_tip0, top_tip1, bottom_tip1, bottom_tip0], dtype="float32")
    return order_points([top_tip0, top_tip1, bottom_tip0, bottom_tip1])


# ------------------------------------------------------------------
# COLOR / GLITCH THEMES (persis dari hand_frame_tracking.py)
# ------------------------------------------------------------------
def render_colorful_glitch(src_small: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(src_small, cv2.COLOR_BGR2HSV).astype(np.float32)

    hue_bins = 7
    bin_size = 180.0 / hue_bins
    hsv[:, :, 0] = np.floor(hsv[:, :, 0] / bin_size) * bin_size + bin_size / 2

    hsv[:, :, 1] = 255
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.35 + 25, 60, 255)

    glitch = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    noise = np.random.randint(-12, 12, glitch.shape, dtype=np.int16)
    return np.clip(glitch.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def render_red_bar_glitch(src_small: np.ndarray) -> np.ndarray:
    out = src_small.copy()
    h = out.shape[0]
    cv2.rectangle(out, (0, int(h * 0.3)), (out.shape[1], int(h * 0.55)), (0, 0, 200), -1)
    return out


_THERMAL_LUT_CACHE: np.ndarray | None = None


def _get_thermal_lut() -> np.ndarray:
    global _THERMAL_LUT_CACHE
    if _THERMAL_LUT_CACHE is not None:
        return _THERMAL_LUT_CACHE

    stops_pos = np.array([0.0, 0.25, 0.5, 0.7, 0.85, 1.0]) * 255
    stops_rgb = np.array([
        [10, 20, 80],
        [0, 150, 200],
        [0, 220, 200],
        [80, 220, 100],
        [180, 230, 60],
        [230, 230, 120],
    ])

    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.interp(np.arange(256), stops_pos, stops_rgb[:, c])

    lut_bgr = lut[:, ::-1].reshape(256, 1, 3).astype(np.uint8)
    _THERMAL_LUT_CACHE = lut_bgr
    return lut_bgr


def render_thermal_theme(src_small: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(src_small, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    return cv2.applyColorMap(gray, _get_thermal_lut())


def make_glitch_canvas(src_small: np.ndarray, mode: int) -> np.ndarray:
    if mode == MODE_NEON:
        return render_colorful_glitch(src_small)
    if mode == MODE_RED_GLITCH:
        return render_red_bar_glitch(src_small)
    if mode == MODE_THERMAL:
        return render_thermal_theme(src_small)
    return src_small.copy()


# ------------------------------------------------------------------
# WARPING (quad -> pixelated canvas -> back to quad) -- persis sama
# ------------------------------------------------------------------
def _warp_triangle(
    src_img: np.ndarray,
    out_w: int,
    out_h: int,
    tri_src: Sequence[Point],
    tri_dst: Sequence[Point],
    interp: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    matrix = cv2.getAffineTransform(
        np.array(tri_src, dtype=np.float32), np.array(tri_dst, dtype=np.float32)
    )
    return cv2.warpAffine(
        src_img, matrix, (out_w, out_h), flags=interp, borderMode=cv2.BORDER_REPLICATE
    )


def _paste_triangle(dst_img: np.ndarray, warped_full: np.ndarray, tri_dst: Sequence[Point]) -> None:
    mask = np.zeros(dst_img.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.array(tri_dst, dtype=np.int32), 255)
    mask_bool = mask.astype(bool)
    dst_img[mask_bool] = warped_full[mask_bool]


def _is_simple_quad(pts: Sequence[Point]) -> bool:
    p0, p1, p2, p3 = (np.asarray(p, dtype=np.float64) for p in pts)

    def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
        d1 = _cross(c, d, a)
        d2 = _cross(c, d, b)
        d3 = _cross(a, b, c)
        d4 = _cross(a, b, d)
        return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))

    return not (_segments_intersect(p0, p1, p2, p3) or _segments_intersect(p1, p2, p3, p0))


_QUAD_SPLIT_DIAG_02 = ((0, 1, 2), (0, 2, 3))
_QUAD_SPLIT_DIAG_13 = ((1, 2, 3), (3, 0, 1))


def _canvas_from_quad(
    img: np.ndarray,
    q_pts: Sequence[Point],
    c_pts: Sequence[Point],
    split: Tuple[Tuple[int, int, int], Tuple[int, int, int]],
    canvas_w: int,
    canvas_h: int,
) -> np.ndarray:
    tri_a_idx, tri_b_idx = split
    tri_a_img = tuple(q_pts[i] for i in tri_a_idx)
    tri_b_img = tuple(q_pts[i] for i in tri_b_idx)
    tri_a_canvas = tuple(c_pts[i] for i in tri_a_idx)
    tri_b_canvas = tuple(c_pts[i] for i in tri_b_idx)

    small = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    warped_a = _warp_triangle(img, canvas_w, canvas_h, tri_a_img, tri_a_canvas)
    _paste_triangle(small, warped_a, tri_a_canvas)
    warped_b = _warp_triangle(img, canvas_w, canvas_h, tri_b_img, tri_b_canvas)
    _paste_triangle(small, warped_b, tri_b_canvas)
    return small


def _quad_from_canvas(
    canvas_img: np.ndarray,
    q_pts: Sequence[Point],
    c_pts: Sequence[Point],
    split: Tuple[Tuple[int, int, int], Tuple[int, int, int]],
    w_img: int,
    h_img: int,
    interp: int,
) -> Tuple[np.ndarray, np.ndarray]:
    tri_a_idx, tri_b_idx = split
    tri_a_img = tuple(q_pts[i] for i in tri_a_idx)
    tri_b_img = tuple(q_pts[i] for i in tri_b_idx)
    tri_a_canvas = tuple(c_pts[i] for i in tri_a_idx)
    tri_b_canvas = tuple(c_pts[i] for i in tri_b_idx)

    out = np.zeros((h_img, w_img, 3), dtype=np.uint8)
    back_a = _warp_triangle(canvas_img, w_img, h_img, tri_a_canvas, tri_a_img, interp)
    _paste_triangle(out, back_a, tri_a_img)
    back_b = _warp_triangle(canvas_img, w_img, h_img, tri_b_canvas, tri_b_img, interp)
    _paste_triangle(out, back_b, tri_b_img)

    coverage = np.zeros((h_img, w_img), dtype=np.uint8)
    cv2.fillConvexPoly(coverage, np.array(tri_a_img, dtype=np.int32), 255)
    cv2.fillConvexPoly(coverage, np.array(tri_b_img, dtype=np.int32), 255)
    return out, coverage


def warp_frame_effect(
    img: np.ndarray,
    quad: np.ndarray,
    pixel_size: int,
    mode: int,
    alpha: float = OVERLAY_ALPHA,
) -> np.ndarray:
    h_img, w_img = img.shape[:2]
    q_pts = (quad[0], quad[1], quad[2], quad[3])

    pad = 4
    x1 = max(0, int(np.floor(min(p[0] for p in q_pts))) - pad)
    y1 = max(0, int(np.floor(min(p[1] for p in q_pts))) - pad)
    x2 = min(w_img, int(np.ceil(max(p[0] for p in q_pts))) + pad)
    y2 = min(h_img, int(np.ceil(max(p[1] for p in q_pts))) + pad)
    if x2 <= x1 or y2 <= y1:
        return img
    roi_w, roi_h = x2 - x1, y2 - y1
    q_pts_local = tuple((float(p[0] - x1), float(p[1] - y1)) for p in q_pts)

    side_a = np.linalg.norm(quad[0] - quad[1])
    side_b = np.linalg.norm(quad[1] - quad[2])
    canvas_w = max(8, int(side_a) // pixel_size)
    canvas_h = max(8, int(side_b) // pixel_size)
    c_pts = ((0, 0), (canvas_w - 1, 0), (canvas_w - 1, canvas_h - 1), (0, canvas_h - 1))

    interp = cv2.INTER_NEAREST if mode == MODE_NEON else cv2.INTER_LINEAR
    warped_sum = np.zeros((roi_h, roi_w, 3), dtype=np.float32)
    coverage_count = np.zeros((roi_h, roi_w), dtype=np.float32)

    quad_is_simple = _is_simple_quad(q_pts)
    splits = (_QUAD_SPLIT_DIAG_02,) if quad_is_simple else (_QUAD_SPLIT_DIAG_02, _QUAD_SPLIT_DIAG_13)

    for split in splits:
        small = _canvas_from_quad(img, q_pts, c_pts, split, canvas_w, canvas_h)
        glitched_small = make_glitch_canvas(small, mode)
        back, coverage = _quad_from_canvas(glitched_small, q_pts_local, c_pts, split, roi_w, roi_h, interp)
        cov_f = (coverage > 0).astype(np.float32)
        warped_sum += back.astype(np.float32) * cov_f[:, :, None]
        coverage_count += cov_f

    safe_count = np.maximum(coverage_count, 1.0)
    warped_back = (warped_sum / safe_count[:, :, None]).astype(np.uint8)

    need = 1 if quad_is_simple else 2
    mask = (coverage_count >= need).astype(np.uint8) * 255
    mask_norm = (cv2.merge([mask, mask, mask]).astype(np.float32) / 255.0) * alpha

    roi = img[y1:y2, x1:x2]
    blended_roi = roi.astype(np.float32) * (1 - mask_norm) + warped_back.astype(np.float32) * mask_norm
    img[y1:y2, x1:x2] = blended_roi.clip(0, 255).astype(np.uint8)
    return img


def draw_single_hand_box(
    img: np.ndarray,
    landmarks_px: Sequence[Point],
    pixel_size: int,
    mode: int,
    alpha: float = OVERLAY_ALPHA,
) -> np.ndarray:
    xs = [p[0] for p in landmarks_px]
    ys = [p[1] for p in landmarks_px]
    x1, y1 = max(0, min(xs) - 20), max(0, min(ys) - 20)
    x2, y2 = min(img.shape[1], max(xs) + 20), min(img.shape[0], max(ys) + 20)
    if x2 <= x1 or y2 <= y1:
        return img

    roi = img[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    small_w = max(1, w // pixel_size)
    small_h = max(1, h // pixel_size)
    small = cv2.resize(roi, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
    glitched = make_glitch_canvas(small, mode)
    pixelated = cv2.resize(glitched, (w, h), interpolation=cv2.INTER_NEAREST)

    blended = roi.astype(np.float32) * (1 - alpha) + pixelated.astype(np.float32) * alpha
    img[y1:y2, x1:x2] = blended.clip(0, 255).astype(np.uint8)
    return img


# ------------------------------------------------------------------
# APP STATE (dipakai bareng oleh semua request, dilindungi lock karena
# Flask dev server jalan multi-thread saat `threaded=True`)
# ------------------------------------------------------------------
@dataclass
class AppState:
    pixel_size: int = DEFAULT_PIXEL_SIZE
    mode: int = MODE_NEON
    twist_enabled: bool = False


state = AppState()
state_lock = threading.Lock()


def process_frame(frame: np.ndarray, result, state: AppState) -> Tuple[np.ndarray, int, List[str]]:
    """Persis logic dari hand_frame_tracking.py: overlay dasar (neon/red-glitch)
    dari jempol+telunjuk 2 tangan, plus overlay ke-2 (thermal) mandiri dari
    telunjuk+jari-tengah kalau ke-4 jari itu sama-sama terbuka."""
    h, w = frame.shape[:2]
    total_fingers = 0
    active_stage_names: List[str] = []

    if not result.hand_landmarks:
        return frame, total_fingers, active_stage_names

    hands_px: List[List[Point]] = []
    hands_flags: List[List[bool]] = []
    for hand_lms in result.hand_landmarks:
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
        hands_px.append(pts)
        flags = extended_finger_flags(pts)
        hands_flags.append(flags)
        total_fingers += sum(flags)

    if len(hands_px) < 2:
        frame = draw_single_hand_box(
            frame, hands_px[0], state.pixel_size, state.mode, alpha=BASE_OVERLAY_ALPHA
        )
        return frame, total_fingers, active_stage_names

    thumb0, index0 = hands_px[0][THUMB_TIP], hands_px[0][INDEX_TIP]
    thumb1, index1 = hands_px[1][THUMB_TIP], hands_px[1][INDEX_TIP]
    middle0, middle1 = hands_px[0][MIDDLE_TIP], hands_px[1][MIDDLE_TIP]

    base_quad = build_quad_from_tips(index0, index1, thumb0, thumb1, twist=state.twist_enabled)
    frame = warp_frame_effect(frame, base_quad, state.pixel_size, state.mode, alpha=BASE_OVERLAY_ALPHA)

    index0_ext, middle0_ext = hands_flags[0][1], hands_flags[0][2]
    index1_ext, middle1_ext = hands_flags[1][1], hands_flags[1][2]
    if index0_ext and middle0_ext and index1_ext and middle1_ext:
        overlay2_quad = build_quad_from_tips(middle0, middle1, index0, index1, twist=state.twist_enabled)
        frame = warp_frame_effect(frame, overlay2_quad, state.pixel_size, MODE_THERMAL)
        active_stage_names.append("theme3")

    return frame, total_fingers, active_stage_names


def draw_hud(frame: np.ndarray, total_fingers: int, active_stage_names: List[str], state: AppState) -> None:
    theme_label = f"mode:{state.mode}"
    if active_stage_names:
        theme_label += " + " + " + ".join(active_stage_names)
    twist_label = "TWIST:ON" if state.twist_enabled else "twist:off"

    cv2.putText(
        frame,
        f"jari:{total_fingers}  {theme_label}  {twist_label}  pixel_size:{state.pixel_size}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255) if state.twist_enabled else (255, 255, 255),
        1,
    )


# ------------------------------------------------------------------
# KAMERA + FLASK STREAM
# ------------------------------------------------------------------
app = Flask(__name__)
cap = cv2.VideoCapture(CAMERA_SOURCE)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_REQUESTED_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_REQUESTED_HEIGHT)
start_time = time.time()


def generate_frames():
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        with state_lock:
            local_state = AppState(**state.__dict__)

        frame, total_fingers, active_stage_names = process_frame(frame, result, local_state)
        draw_hud(frame, total_fingers, active_stage_names, local_state)

        ok2, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok2:
            continue
        frame_bytes = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")


# ------------------------------------------------------------------
# ROUTES: video stream + kontrol lewat tombol web (pengganti keyboard)
# ------------------------------------------------------------------
@app.route("/")
def index():
    return """
    <html>
      <head>
        <title>Hand Frame Tracking</title>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <style>
          html, body { margin:0; background:#000; height:100%; overflow:hidden;
            font-family: sans-serif; }
          #wrap { display:flex; flex-direction:column; height:100vh; height:100dvh; }
          #video-wrap { flex:1; min-height:0; display:flex; align-items:center;
            justify-content:center; overflow:hidden; }
          img { max-width:100%; max-height:100%; width:auto; height:auto;
            min-height:0; object-fit:contain; display:block; }
          #controls { flex:0 0 auto; display:flex; flex-wrap:wrap; gap:6px; padding:8px;
            background:#111; justify-content:center; }
          button { flex:1 1 auto; min-width:64px; padding:10px 8px; font-size:13px;
            border:none; border-radius:6px; background:#333; color:#fff; }
          button.active { background:#0a84ff; }
        </style>
      </head>
      <body>
        <div id="wrap">
          <div id="video-wrap"><img src="/video"></div>
          <div id="controls">
            <button id="mode1" onclick="setMode(1)">1: Neon</button>
            <button id="mode2" onclick="setMode(2)">2: Red Glitch</button>
            <button id="twist" onclick="toggleTwist()">TWIST</button>
            <button onclick="changePixel(-2)">- Pixel</button>
            <button onclick="changePixel(2)">+ Pixel</button>
          </div>
        </div>
        <script>
          async function refreshState() {
            const res = await fetch('/state');
            const s = await res.json();
            document.getElementById('mode1').classList.toggle('active', s.mode === 1);
            document.getElementById('mode2').classList.toggle('active', s.mode === 2);
            document.getElementById('twist').classList.toggle('active', s.twist_enabled);
          }
          async function setMode(m) {
            await fetch('/set_mode/' + m, { method: 'POST' });
            refreshState();
          }
          async function toggleTwist() {
            await fetch('/toggle_twist', { method: 'POST' });
            refreshState();
          }
          async function changePixel(delta) {
            await fetch('/change_pixel/' + delta, { method: 'POST' });
            refreshState();
          }
          refreshState();
        </script>
      </body>
    </html>
    """


@app.route("/video")
def video():
    return Response(generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/state")
def get_state():
    with state_lock:
        return jsonify(pixel_size=state.pixel_size, mode=state.mode, twist_enabled=state.twist_enabled)


@app.route("/set_mode/<int:mode>", methods=["POST"])
def set_mode(mode: int):
    if mode in (MODE_NEON, MODE_RED_GLITCH):
        with state_lock:
            state.mode = mode
    return get_state()


@app.route("/toggle_twist", methods=["POST"])
def toggle_twist():
    with state_lock:
        state.twist_enabled = not state.twist_enabled
    return get_state()


@app.route("/change_pixel/<int(signed=True):delta>", methods=["POST"])
def change_pixel(delta: int):
    with state_lock:
        state.pixel_size = max(MIN_PIXEL_SIZE, min(MAX_PIXEL_SIZE, state.pixel_size + delta))
    return get_state()


if __name__ == "__main__":
    print("Buka browser di HP, lalu akses alamat laptop ini di port 5000")
    print("Contoh: http://<IP-LAPTOP-KAMU>:5000")
    app.run(host="0.0.0.0", port=5000, threaded=True)