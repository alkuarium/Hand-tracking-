"""
Jalankan file ini SEKALI SAJA untuk mendownload model deteksi landmark tangan
(hand_landmarker.task) dari Google, lalu simpan di folder yang sama dengan
script utama hand_frame_tracking.py

Cara pakai:
    python download_hand_model.py
"""
import urllib.request

url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
filename = "hand_landmarker.task"

print(f"Mendownload {filename} dari Google (mediapipe models)...")
urllib.request.urlretrieve(url, filename)
print("Selesai! File tersimpan di folder ini:", filename)
