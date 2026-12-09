# Public dataset

`raw/kinivi_keypoint.csv` comes from
[kinivi/hand-gesture-recognition-mediapipe](https://github.com/kinivi/hand-gesture-recognition-mediapipe)
(file `model/keypoint_classifier/keypoint.csv`), the English fork of
[Kazuhito00/hand-gesture-recognition-using-mediapipe](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe).
Licence: Apache License 2.0 (`raw/LICENSE-kinivi.txt`). The file is unchanged.

| Class id | Their label | GestureDoc label | Samples |
|---|---|---|---|
| 0 | Open | open_palm | 1522 |
| 1 | Close | fist (rest, writes nothing) | 1572 |
| 2 | Pointer | point | 1356 |
| 3 | OK | ok_sign | 337 |

Format: one row per sample, the class id and then 21 MediaPipe hand landmarks as x, y
(relative to the wrist, in image pixels, divided by the largest absolute value). No z (depth).
The original Kazuhito00 file is the same data without the OK class, so only the kinivi file is used.

Used by `backend/datasets.py` to (1) add real hand samples when training the model and
(2) test the built-in rule-based gestures.

`raw/kinivi_point_history.csv` (same repository and licence, file
`model/point_history_classifier/point_history.csv`, unchanged): 5,296 paths of the index fingertip,
each 16 (x, y) positions relative to the first one, divided by the image width and height
(their camera: 960 x 540, mirrored selfie view). Used by `backend/motion.py` for the moving gestures.

| Class id | Their label | GestureDoc label | Samples |
|---|---|---|---|
| 0 | Stop | stop (finger still) | 1481 |
| 1 | Clockwise | circle_clockwise | 1234 |
| 2 | Counter Clockwise | circle_counterclockwise | 1279 |
| 3 | Move | move (any other movement) | 1302 |

Download both again with `python tools/download_datasets.py`.
