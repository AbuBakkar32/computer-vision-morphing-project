"""
Author: Abu Bakkar Siddikk
Date: 2026-12-30

Description: Download the three ready made models used by this project.

1. YuNet face detector, ONNX, from the OpenCV model zoo.
2. SFace face recogniser, ONNX, from the OpenCV model zoo.
3. MediaPipe Face Landmarker task model, from Google MediaPipe storage.
   It gives the 468 Face Mesh landmarks.

Run: .venv/bin/python download_models.py
"""
import urllib.request
from pathlib import Path

MODELS = {
    "face_detection_yunet_2023mar.onnx":
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
    "face_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
}

if __name__ == "__main__":
    out = Path(__file__).parent / "models"
    out.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        dest = out / name
        if dest.exists() and dest.stat().st_size > 100_000:
            print(f"{name} already present")
            continue
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(url, dest)
        print(f"  saved {dest.stat().st_size / 1e6:.1f} MB")
