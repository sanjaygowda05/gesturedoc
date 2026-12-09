"""Download the MediaPipe hand landmark model once so the app also works offline."""
import urllib.request
from pathlib import Path

URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
       "hand_landmarker/float16/1/hand_landmarker.task")
dest = Path(__file__).resolve().parent.parent / "frontend" / "models" / "hand_landmarker.task"
dest.parent.mkdir(parents=True, exist_ok=True)
print("Downloading", URL)
urllib.request.urlretrieve(URL, dest)
print("Saved to", dest, f"({dest.stat().st_size / 1e6:.1f} MB)")
