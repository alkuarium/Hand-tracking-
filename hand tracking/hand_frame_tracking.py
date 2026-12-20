"""
Efek "Frame Tracking" mengikuti pose 2 tangan (bentuk L + Ꞁ jadi persegi panjang).

Sebelum jalankan ini, download dulu model-nya (sekali saja):
    py -3.11 download_hand_model.py

Lalu jalankan:
    py -3.11 hand_frame_tracking.py

Install (kalau belum):
    pip install opencv-python numpy mediapipe

Kontrol saat program jalan:
    q       -> keluar
    1       -> mode efek "pixel warna-warni neon" (overlay dasar/default)
    2       -> mode efek "red bar glitch"
    + / -   -> perbesar / perkecil resolusi pixel (semakin kecil angka = semakin kotak-kotak besar)
    t       -> toggle mode TWIST (on/off)

Mode TWIST (tombol t):
    Normal (default, OFF): 4 sudut overlay selalu "diluruskan" otomatis
    (order_points) jadi kotak/persegi panjang rapi, apapun rotasi tangan.

    TWIST (ON): sudut overlay dikunci berdasarkan IDENTITAS jari (jempol
    tangan-kiri selalu jadi sudut A, dst), bukan posisi. Efeknya: kalau
    salah satu tangan diputar/dibalik sampai jempol & telunjuknya
    "ketuker" posisi atas-bawah, sisi-sisi quad bakal BENERAN MENYILANG
    (bentuknya jadi kayak kupu-kupu / 2 segitiga ketemu di satu titik),
    dan konten di dalamnya ikut ke-pelintir (perspective warp mengikuti
    bentuk menyilang itu apa adanya, nggak dikoreksi). Tracking tetap
    real-time mengikuti gerakan tangan.

Fitur tambahan:
    Semua overlay AGAK TRANSPARAN, jadi video asli masih keliatan tipis
    di balik pola/teksturnya. Overlay PERTAMA/dasar (mode 1/2) sengaja
    dibikin lebih tebal/kurang transparan (lihat BASE_OVERLAY_ALPHA)
    dibanding overlay tumpukan berikutnya (lihat OVERLAY_ALPHA).

    Overlay DASAR/DEFAULT (mode 1/2) selalu terpasang di antara
    jempol+telunjuk 2 tangan seperti biasa -> tema pixel warna-warni neon
    (mode 1) atau red bar glitch (mode 2).

    Overlay ke-2 (tema thermal/night-vision hijau-kuning-cyan) MANDIRI --
    dihitung langsung dari ujung TELUNJUK + JARI TENGAH kedua tangan,
    bukan numpuk/nyambung ke overlay dasar lagi. Jadi tetap bisa muncul
    walau overlay dasar nggak kebaca kamera dengan baik (mis. jempol
    nggak kelihatan/di luar frame). Syarat munculnya: telunjuk + jari
    tengah SAMA-SAMA terbuka di kedua tangan (4 jari itu sendiri yang
    bikin sudutnya), bukan lagi total hitungan jari gabungan.
"""

from __future__ import annotations

import os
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

Point = Tuple[int, int]

# ------------------------------------------------------------------
# EFFECT MODES
# ------------------------------------------------------------------
MODE_NEON = 1        # overlay dasar: pixel warna-warni neon
MODE_RED_GLITCH = 2  # overlay dasar: red bar glitch
MODE_THERMAL = 3     # overlay ke-2: thermal / night-vision

# ------------------------------------------------------------------
# TUNABLES
# ------------------------------------------------------------------
DEFAULT_PIXEL_SIZE = 16     # semakin kecil, semakin kasar/kotak-kotak efeknya
MIN_PIXEL_SIZE = 4
MAX_PIXEL_SIZE = 60
PIXEL_SIZE_STEP = 2

OVERLAY_ALPHA = 0.72        # transparansi overlay tumpukan ke-2 dst (1.0 = solid penuh)
BASE_OVERLAY_ALPHA = 0.88   # transparansi overlay PERTAMA/dasar (mode 1/2)

CAM_REQUESTED_WIDTH = 1920
CAM_REQUESTED_HEIGHT = 1080

WINDOW_NAME = "Hand Frame Tracking Effect"

# ------------------------------------------------------------------
# MEDIAPIPE HAND LANDMARK INDICES
# ------------------------------------------------------------------
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12

# Landmark index lengkap yang dipakai untuk hitung jari terbuka
# (urutan: thumb, index, middle, ring, pinky)
FINGER_TIPS = [4, 8, 12, 16, 20]
FINGER_PIPS = [3, 6, 10, 14, 18]   # sendi tengah tiap jari (thumb pakai IP)
FINGER_MCPS = [2, 5, 9, 13, 17]    # pangkal jari (dekat telapak)


def load_hand_landmarker() -> HandLandmarker:
    """Muat model hand-landmarker dari file lokal, atau berhenti dengan
    pesan yang jelas kalau file model belum ada."""
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
    if not os.path.exists(model_path):
        raise SystemExit(
            f"File model '{model_path}' tidak ditemukan.\n"
            "Jalankan dulu: py -3.11 download_hand_model.py"
        )

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return HandLandmarker.create_from_options(options)


# ------------------------------------------------------------------
# HAND GEOMETRY HELPERS
# ------------------------------------------------------------------
def extended_finger_flags(landmarks_px: Sequence[Point]) -> List[bool]:
    """Cek tiap jari (urutan: thumb, index, middle, ring, pinky) apakah dia
    terbuka/extended, berdasarkan jarak tip vs pip terhadap wrist (lebih
    tahan terhadap rotasi tangan dibanding cuma bandingin koordinat y).
    Return list 5 bool, urutannya sama kayak FINGER_TIPS."""
    pts = np.array(landmarks_px, dtype="float32")
    wrist = pts[WRIST]

    flags = []
    for tip_idx, pip_idx, mcp_idx in zip(FINGER_TIPS, FINGER_PIPS, FINGER_MCPS):
        dist_tip = np.linalg.norm(pts[tip_idx] - wrist)
        dist_pip = np.linalg.norm(pts[pip_idx] - wrist)
        dist_mcp = np.linalg.norm(pts[mcp_idx] - wrist)

        # jari dianggap terbuka kalau ujungnya jelas lebih jauh dari wrist
        # dibanding sendi-sendi di bawahnya
        flags.append(bool(dist_tip > dist_pip > dist_mcp * 0.95))

    return flags


def count_extended_fingers(landmarks_px: Sequence[Point]) -> int:
    """Total jari terbuka pada satu tangan (dipakai buat label 'jari:N' di layar)."""
    return sum(extended_finger_flags(landmarks_px))


def order_points(pts: Sequence[Point]) -> np.ndarray:
    """Urutkan 4 titik jadi: top-left, top-right, bottom-right, bottom-left."""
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
    """Bikin quad LANGSUNG dari 4 titik ujung jari (2 titik buat sisi atas,
    2 titik buat sisi bawah) -- MANDIRI, nggak bergantung ke quad/overlay
    lain. Jadi overlay ini tetap bisa muncul walaupun overlay lain nggak
    kedetect/nggak kebaca kamera dengan baik.

    twist=False (default): 4 titik disortir ulang otomatis (order_points)
        jadi selalu rapi kayak kotak, apapun rotasi tangan.
    twist=True: sudut dikunci berdasarkan IDENTITAS jari (bukan posisi),
        jadi kalau salah satu tangan diputar/dibalik, sisi-sisinya bisa
        beneran menyilang -> efek "kepelintir".
    """
    top_tip0 = np.array(top_tip0, dtype="float32")
    top_tip1 = np.array(top_tip1, dtype="float32")
    bottom_tip0 = np.array(bottom_tip0, dtype="float32")
    bottom_tip1 = np.array(bottom_tip1, dtype="float32")

    if twist:
        return np.array([top_tip0, top_tip1, bottom_tip1, bottom_tip0], dtype="float32")
    return order_points([top_tip0, top_tip1, bottom_tip0, bottom_tip1])


# ------------------------------------------------------------------
# COLOR / GLITCH THEMES
# ------------------------------------------------------------------
def render_colorful_glitch(src_small: np.ndarray) -> np.ndarray:
    """Efek 'pixel warna-warni neon': konten asli diposterize per blok warna
    jadi patch-patch neon (cyan/magenta/kuning/hijau/biru), saturasi &
    kecerahan digenjot abis biar norak/glitchy."""
    hsv = cv2.cvtColor(src_small, cv2.COLOR_BGR2HSV).astype(np.float32)

    # posterize hue jadi beberapa bin warna diskrit -> blok2 warna neon
    hue_bins = 7
    bin_size = 180.0 / hue_bins
    hsv[:, :, 0] = np.floor(hsv[:, :, 0] / bin_size) * bin_size + bin_size / 2

    hsv[:, :, 1] = 255                                          # saturasi maksimal
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.35 + 25, 60, 255)   # cerah & kontras

    glitch = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # sedikit noise per-pixel biar berasa glitchy, bukan gradasi mulus
    noise = np.random.randint(-12, 12, glitch.shape, dtype=np.int16)
    return np.clip(glitch.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def render_red_bar_glitch(src_small: np.ndarray) -> np.ndarray:
    """Efek 'red bar glitch': satu bar merah solid ditimpakan di tengah gambar."""
    out = src_small.copy()
    h = out.shape[0]
    cv2.rectangle(out, (0, int(h * 0.3)), (out.shape[1], int(h * 0.55)), (0, 0, 200), -1)
    return out


_THERMAL_LUT_CACHE: np.ndarray | None = None


def _get_thermal_lut() -> np.ndarray:
    """Bikin lookup-table warna 'thermal camera' (biru gelap -> cyan -> hijau
    -> kuning-hijau). Dibikin sekali & dicache."""
    global _THERMAL_LUT_CACHE
    if _THERMAL_LUT_CACHE is not None:
        return _THERMAL_LUT_CACHE

    # titik kontrol warna (posisi 0-1, warna RGB), diurutkan dari gelap ke terang
    stops_pos = np.array([0.0, 0.25, 0.5, 0.7, 0.85, 1.0]) * 255
    stops_rgb = np.array([
        [10, 20, 80],     # biru navy gelap
        [0, 150, 200],    # biru-cyan
        [0, 220, 200],    # cyan
        [80, 220, 100],   # hijau
        [180, 230, 60],   # hijau-kuning
        [230, 230, 120],  # kuning pucat (highlight)
    ])

    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.interp(np.arange(256), stops_pos, stops_rgb[:, c])

    lut_bgr = lut[:, ::-1].reshape(256, 1, 3).astype(np.uint8)  # RGB -> BGR
    _THERMAL_LUT_CACHE = lut_bgr
    return lut_bgr


def render_thermal_theme(src_small: np.ndarray) -> np.ndarray:
    """Efek 'thermal/night-vision': kecerahan video asli dipetakan ke gradasi
    biru->cyan->hijau->kuning pakai LUT, jadi kontur objek asli tetap kebaca
    tapi warnanya false-color."""
    gray = cv2.cvtColor(src_small, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # ratakan kontras biar gradasinya rata
    return cv2.applyColorMap(gray, _get_thermal_lut())


def make_glitch_canvas(src_small: np.ndarray, mode: int) -> np.ndarray:
    """Buat efek pixel/glitch dari canvas kecil (sudah otomatis 'pixelated' karena kecil)."""
    if mode == MODE_NEON:
        return render_colorful_glitch(src_small)
    if mode == MODE_RED_GLITCH:
        return render_red_bar_glitch(src_small)
    if mode == MODE_THERMAL:
        return render_thermal_theme(src_small)
    return src_small.copy()


# ------------------------------------------------------------------
# WARPING (quad -> pixelated canvas -> back to quad)
# ------------------------------------------------------------------
def _warp_triangle(
    src_img: np.ndarray,
    out_w: int,
    out_h: int,
    tri_src: Sequence[Point],
    tri_dst: Sequence[Point],
    interp: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Warp src_img pakai AFFINE transform (3 titik correspondence: tri_src -> tri_dst),
    hasil di-resize ke (out_w, out_h).
    Affine transform (3 titik) SELALU well-defined buat segitiga apapun --
    beda dari perspective transform (4 titik) yang bisa 'meledak ke infinity'
    kalau 4 titiknya disusun menyilang/bowtie (ini yang bikin overlay TWIST
    jadi hitam total, cuma nyisa sedikit gambar di pinggir)."""
    matrix = cv2.getAffineTransform(
        np.array(tri_src, dtype=np.float32), np.array(tri_dst, dtype=np.float32)
    )
    return cv2.warpAffine(
        src_img, matrix, (out_w, out_h), flags=interp, borderMode=cv2.BORDER_REPLICATE
    )


def _paste_triangle(dst_img: np.ndarray, warped_full: np.ndarray, tri_dst: Sequence[Point]) -> None:
    """Tempel bagian SEGITIGA tri_dst dari warped_full ke dst_img (in-place)."""
    mask = np.zeros(dst_img.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.array(tri_dst, dtype=np.int32), 255)
    mask_bool = mask.astype(bool)
    dst_img[mask_bool] = warped_full[mask_bool]


def _is_simple_quad(pts: Sequence[Point]) -> bool:
    """Cek apakah quad (q0,q1,q2,q3) itu 'simple' (sisi-sisinya nggak saling
    silang) atau 'bowtie' (menyilang, kayak pas TWIST + tangan diputar).

    Ini penting buat PERFORMA: kalau quad-nya simple, diagonal q0-q2 dan
    diagonal q1-q3 SELALU menghasilkan triangulasi yang nutupin AREA PERSIS
    SAMA (lihat catatan panjang di warp_frame_effect) -- jadi ngitung
    dua-duanya itu kerja dua kali buat hasil yang identik alias mubazir.
    Kita cuma BENERAN butuh dua triangulasi pas quad-nya bowtie."""
    p0, p1, p2, p3 = (np.asarray(p, dtype=np.float64) for p in pts)

    def _cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def _segments_intersect(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
        d1 = _cross(c, d, a)
        d2 = _cross(c, d, b)
        d3 = _cross(a, b, c)
        d4 = _cross(a, b, d)
        return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))

    # bowtie terjadi kalau salah satu pasangan sisi "berhadapan" (q0q1 vs
    # q2q3, atau q1q2 vs q3q0) saling silang.
    return not (_segments_intersect(p0, p1, p2, p3) or _segments_intersect(p1, p2, p3, p0))


# Dua cara membagi quad (q0,q1,q2,q3) jadi 2 segitiga, tergantung diagonal
# mana yang dipakai. Untuk diagonal manapun, 2 titik ujung diagonal itu jadi
# "titik bersama" yang muncul di KEDUA segitiga (gerakannya konsisten di
# seluruh quad), sedangkan 2 titik lainnya masing-masing cuma nempel di SATU
# segitiga (gerakannya cuma kepakai di separuh quad). Makanya kalau cuma
# pakai SATU diagonal terus-terusan, sisi yang "titik lone"-nya kebetulan
# nggak banyak bergerak bakal keliatan diem/macet pas TWIST.
_QUAD_SPLIT_DIAG_02 = ((0, 1, 2), (0, 2, 3))  # diagonal q0-q2
_QUAD_SPLIT_DIAG_13 = ((1, 2, 3), (3, 0, 1))  # diagonal q1-q3


def _canvas_from_quad(
    img: np.ndarray,
    q_pts: Sequence[Point],
    c_pts: Sequence[Point],
    split: Tuple[Tuple[int, int, int], Tuple[int, int, int]],
    canvas_w: int,
    canvas_h: int,
) -> np.ndarray:
    """Ambil isi quad q_pts dari img -> canvas kecil canvas_w x canvas_h,
    dibagi jadi 2 segitiga sesuai `split` (pasangan index 0-3)."""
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
    """Warp canvas_img balik ke bentuk quad q_pts (di dalam frame w_img x h_img),
    dibagi jadi 2 segitiga sesuai `split`. Area di luar quad tetap 0/hitam.
    Return (gambar_hasil_warp, mask_coverage) -- mask_coverage nunjukin pixel
    mana aja yang beneran ketutup sama triangulasi split ini (dibutuhin buat
    blending yang bener, lihat catatan di warp_frame_effect)."""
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
    """Ambil isi frame di dalam quad (4 titik), pixelate/glitch, lalu tempel balik
    mengikuti bentuk & rotasi quad tersebut. alpha < 1 bikin overlay agak
    transparan, jadi video aslinya tetap keliatan tipis di baliknya.

    Quad dipecah jadi 2 SEGITIGA dan tiap segitiga diwarp pakai affine
    transform sendiri-sendiri -- ini yang bikin overlay tetap kebentuk
    dengan benar walaupun quad-nya menyilang/bowtie (mode TWIST), karena
    affine transform (beda dari perspective) nggak pernah 'meledak' apapun
    susunan titiknya.

    PENTING: pembagiannya dilakukan DUA KALI, sekali pakai diagonal q0-q2
    dan sekali pakai diagonal q1-q3, lalu hasilnya di-BLEND. Kalau cuma
    pakai satu diagonal (dulu: fixed, sempat juga dicoba: dipilih dinamis),
    akan selalu ada 2 dari 4 titik yang jadi "titik bersama" (gerakannya
    kepakai di seluruh quad) dan 2 titik lain yang "kesepian" (cuma kepakai
    di separuh quad) -- sisi yang kebagian titik "kesepian" itu yang
    keliatan diem/macet pas TWIST.

    CATATAN PENTING #2: pas quad-nya BENERAN menyilang/bowtie (mode TWIST
    aktif & tangan diputar), triangulasi diagonal q0-q2 dan diagonal q1-q3
    itu TIDAK selalu nutupin AREA YANG SAMA -- beda dari quad biasa/simple
    yang kedua diagonalnya selalu nutupin luas total yang identik. Makanya
    blending-nya nggak boleh asal dibagi 2 rata; pixel yang cuma ketutup
    SATU triangulasi (bukan dua-duanya) harus dipakai APA ADANYA dari
    triangulasi itu, bukan dirata-rata sama hitam/kosong dari triangulasi
    yang nggak nutupin situ -- itu yang bikin muncul segitiga item transparan
    kalau dipaksa dibagi 2 rata terus.
    """
    h_img, w_img = img.shape[:2]
    q_pts = (quad[0], quad[1], quad[2], quad[3])

    # --- OPTIMASI #1: kerja cuma di BOUNDING BOX quad, bukan full frame ---
    # Sebelumnya _quad_from_canvas (warp balik) & semua array float32 di
    # bawah ini dihitung di ukuran FULL FRAME KAMERA (mis. 1920x1080) padahal
    # overlay-nya cuma nutupin area kecil di tengah layar -- ini penyebab
    # utama lag, apalagi kepakai 2x per frame (overlay dasar + thermal) dan
    # bisa 2x lagi kalau dua triangulasi jalan. Dengan crop ke bounding box
    # quad, kerjanya proporsional ke UKURAN OVERLAY, bukan ukuran kamera.
    pad = 4
    x1 = max(0, int(np.floor(min(p[0] for p in q_pts))) - pad)
    y1 = max(0, int(np.floor(min(p[1] for p in q_pts))) - pad)
    x2 = min(w_img, int(np.ceil(max(p[0] for p in q_pts))) + pad)
    y2 = min(h_img, int(np.ceil(max(p[1] for p in q_pts))) + pad)
    if x2 <= x1 or y2 <= y1:
        return img
    roi_w, roi_h = x2 - x1, y2 - y1
    q_pts_local = tuple((float(p[0] - x1), float(p[1] - y1)) for p in q_pts)

    # perkirakan ukuran canvas kecil dari luas quad (biar proporsi pixel konsisten)
    side_a = np.linalg.norm(quad[0] - quad[1])
    side_b = np.linalg.norm(quad[1] - quad[2])
    canvas_w = max(8, int(side_a) // pixel_size)
    canvas_h = max(8, int(side_b) // pixel_size)
    c_pts = ((0, 0), (canvas_w - 1, 0), (canvas_w - 1, canvas_h - 1), (0, canvas_h - 1))

    interp = cv2.INTER_NEAREST if mode == MODE_NEON else cv2.INTER_LINEAR
    warped_sum = np.zeros((roi_h, roi_w, 3), dtype=np.float32)
    coverage_count = np.zeros((roi_h, roi_w), dtype=np.float32)

    # --- OPTIMASI #2: skip triangulasi ke-2 kalau quad-nya SIMPLE ---
    # Diagonal q0-q2 dan q1-q3 cuma menghasilkan area berbeda kalau quad-nya
    # bowtie/menyilang (lihat _is_simple_quad). Selama nggak menyilang (mode
    # normal, atau TWIST tapi tangan belum sampai menyilang), dua-duanya
    # identik -- ngitung sekali aja udah cukup & separuh lebih hemat.
    quad_is_simple = _is_simple_quad(q_pts)
    splits = (_QUAD_SPLIT_DIAG_02,) if quad_is_simple else (_QUAD_SPLIT_DIAG_02, _QUAD_SPLIT_DIAG_13)

    for split in splits:
        # ambil isi quad dari frame asli -> canvas kecil (ini yang bikin "pixelated")
        # (masih pakai q_pts koordinat ASLI, karena sumbernya "img" full frame)
        small = _canvas_from_quad(img, q_pts, c_pts, split, canvas_w, canvas_h)
        glitched_small = make_glitch_canvas(small, mode)
        # warp balik: dari canvas kecil ke bentuk quad, TAPI cuma di ukuran
        # ROI lokal (q_pts_local, roi_w, roi_h) -- bukan full frame lagi
        back, coverage = _quad_from_canvas(glitched_small, q_pts_local, c_pts, split, roi_w, roi_h, interp)
        cov_f = (coverage > 0).astype(np.float32)
        warped_sum += back.astype(np.float32) * cov_f[:, :, None]
        coverage_count += cov_f

    safe_count = np.maximum(coverage_count, 1.0)
    warped_back = (warped_sum / safe_count[:, :, None]).astype(np.uint8)

    # mask final = IRISAN (intersection) ke-2 triangulasi kalau quad bowtie
    # (biar bentuknya jadi kupu-kupu/jam-pasir yang bener, bukan balik jadi
    # persegi panjang penuh -- lihat penjelasan panjang soal ini di git log),
    # atau minimal 1 kalau quad-nya simple (memang cuma ada 1 triangulasi).
    need = 1 if quad_is_simple else 2
    mask = (coverage_count >= need).astype(np.uint8) * 255
    mask_norm = (cv2.merge([mask, mask, mask]).astype(np.float32) / 255.0) * alpha

    # blend transparan HANYA di dalam ROI, lalu tempel balik ke frame penuh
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
    """Kalau cuma 1 tangan terdeteksi: pixelate area bounding box tangan itu saja
    (dengan transparansi yang sama kayak overlay lainnya)."""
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
# APP STATE + MAIN LOOP
# ------------------------------------------------------------------
@dataclass
class AppState:
    pixel_size: int = DEFAULT_PIXEL_SIZE
    mode: int = MODE_NEON
    twist_enabled: bool = False


def open_camera() -> Tuple[cv2.VideoCapture, int, int]:
    """Buka webcam default, minta resolusi setinggi mungkin, lalu baca
    ukuran ASLI yang benar-benar dipakai kamera (device/driver yang
    menentukan nilai aktualnya)."""
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        raise RuntimeError("Webcam tidak terdeteksi.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_REQUESTED_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_REQUESTED_HEIGHT)

    cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return cap, cam_w, cam_h


def process_frame(frame: np.ndarray, result, state: AppState) -> Tuple[np.ndarray, int, List[str]]:
    """Terapkan semua overlay efek ke satu frame berdasarkan hasil deteksi
    tangan. Return (frame_baru, total_jari, nama_stage_aktif)."""
    h, w = frame.shape[:2]
    total_fingers = 0
    active_stage_names: List[str] = []

    if not result.hand_landmarks:
        return frame, total_fingers, active_stage_names

    hands_px: List[List[Point]] = []
    hands_flags: List[List[bool]] = []  # per tangan: [thumb, index, middle, ring, pinky]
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

    # ambil ujung jempol + telunjuk dari 2 tangan pertama -> 4 titik sudut
    thumb0, index0 = hands_px[0][THUMB_TIP], hands_px[0][INDEX_TIP]
    thumb1, index1 = hands_px[1][THUMB_TIP], hands_px[1][INDEX_TIP]
    middle0, middle1 = hands_px[0][MIDDLE_TIP], hands_px[1][MIDDLE_TIP]

    # overlay DASAR (mode 1/2): dari jempol+telunjuk kedua tangan
    base_quad = build_quad_from_tips(index0, index1, thumb0, thumb1, twist=state.twist_enabled)
    frame = warp_frame_effect(frame, base_quad, state.pixel_size, state.mode, alpha=BASE_OVERLAY_ALPHA)

    # overlay KE-2 (thermal): MANDIRI, dihitung langsung dari ujung TELUNJUK +
    # JARI TENGAH kedua tangan. Syarat muncul: telunjuk + jari tengah
    # SAMA-SAMA terbuka di kedua tangan.
    index0_ext, middle0_ext = hands_flags[0][1], hands_flags[0][2]
    index1_ext, middle1_ext = hands_flags[1][1], hands_flags[1][2]
    if index0_ext and middle0_ext and index1_ext and middle1_ext:
        overlay2_quad = build_quad_from_tips(middle0, middle1, index0, index1, twist=state.twist_enabled)
        frame = warp_frame_effect(frame, overlay2_quad, state.pixel_size, MODE_THERMAL)
        active_stage_names.append("theme3")

    return frame, total_fingers, active_stage_names


def draw_hud(frame: np.ndarray, total_fingers: int, active_stage_names: List[str], state: AppState) -> None:
    """Gambar teks status (jari, mode, twist, ukuran pixel, kontrol) di pojok kiri atas."""
    theme_label = f"mode:{state.mode}"
    if active_stage_names:
        theme_label += " + " + " + ".join(active_stage_names)
    twist_label = "TWIST:ON" if state.twist_enabled else "twist:off"

    cv2.putText(
        frame,
        f"jari:{total_fingers}  {theme_label}  {twist_label}  pixel_size:{state.pixel_size}  "
        "(q=keluar, 1/2=ganti mode, t=twist, +/-=ubah ukuran)",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255) if state.twist_enabled else (255, 255, 255),
        1,
    )


def handle_key(key: int, state: AppState) -> bool:
    """Proses satu keypress. Return False kalau program harus berhenti."""
    if key == ord("q"):
        return False
    elif key == ord("1"):
        state.mode = MODE_NEON
    elif key == ord("2"):
        state.mode = MODE_RED_GLITCH
    elif key == ord("t"):
        state.twist_enabled = not state.twist_enabled
    elif key in (ord("+"), ord("=")):
        state.pixel_size = min(MAX_PIXEL_SIZE, state.pixel_size + PIXEL_SIZE_STEP)
    elif key in (ord("-"), ord("_")):
        state.pixel_size = max(MIN_PIXEL_SIZE, state.pixel_size - PIXEL_SIZE_STEP)
    return True


def main() -> None:
    landmarker = load_hand_landmarker()
    state = AppState()

    try:
        cap, cam_w, cam_h = open_camera()
    except RuntimeError as exc:
        print(exc)
        return

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, cam_w, cam_h)

    start_time = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            frame, total_fingers, active_stage_names = process_frame(frame, result, state)
            draw_hud(frame, total_fingers, active_stage_names, state)

            cv2.imshow(WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if not handle_key(key, state):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()