"""Download the public hand-keypoint dataset (one time, needs internet).

kinivi/hand-gesture-recognition-mediapipe, English fork of Kazuhito00/hand-gesture-recognition-using-mediapipe,
Apache License 2.0. 4,787 MediaPipe hand samples (Open, Close, Pointer, OK) and 5,296 index-fingertip
paths (Stop, Clockwise, Counter Clockwise, Move).
The project already ships a copy in datasets/raw/; run this only if it is missing.
"""
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/kinivi/hand-gesture-recognition-mediapipe/main/"
FILES = {
    "model/keypoint_classifier/keypoint.csv": "kinivi_keypoint.csv",
    "model/point_history_classifier/point_history.csv": "kinivi_point_history.csv",
    "LICENSE": "LICENSE-kinivi.txt",
}
dest = Path(__file__).resolve().parent.parent / "datasets" / "raw"
dest.mkdir(parents=True, exist_ok=True)
for src, name in FILES.items():
    print("Downloading", BASE + src)
    urllib.request.urlretrieve(BASE + src, dest / name)
    print("Saved to", dest / name, f"({(dest / name).stat().st_size / 1e3:.0f} KB)")
