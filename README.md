# GestureDoc - AI-Powered Hand Gesture Recognition and Intelligent Document Generation

Webcam -> hand landmarks for both hands (MediaPipe) -> gesture recognition (built-in rules or a trained scikit-learn model, plus moving gestures) -> text (words or spelled letters) -> organised document in English or an Indian language -> PDF, text file and speech.

## What is new compared with the related projects: confidence-aware review
In the reviewed repositories a recognised gesture goes straight into the output, so a misread gesture silently ends up in the text or speech. GestureDoc keeps, for every recognised word, the average confidence over the hold and the runner-up gestures from the classifier:
- Words recognised below 90% confidence are flagged in the token list (amber, dashed, `?`).
- Click any word to open a small menu: **Correct** (keep), **Change to** the next most likely gestures (with their confidence), or **Remove**.
- The Compose tab counts how many were confirmed, changed or removed, which gives a human-in-the-loop error measure for the report.
This is a human-in-the-loop design: the system admits when it is unsure and lets the user fix it in one tap, so the document and PDF contain what the user meant, not what the camera guessed.

## Air writing (draw letters with one finger)
Tick *Air writing* in the Compose tab. Only the index finger is used: **index finger up and middle finger down = pen down**; any other hand shape, or no hand = pen up. Draw a capital letter in the air (big and slowly, the orange line shows the ink). A letter ends after 1 second with the pen up (letters with several strokes such as E, F, H, T are fine); about 2.5 more seconds adds a space. Letters join into words (R, A, V, I = Ravi) and are also available to the review feature: unsure letters are flagged and you can change them to the next most likely letter.

How it works (`frontend/airwrite.js`): the fingertip path is mirrored like the screen, resampled to 32 points and scaled to a box, then matched against stroke templates of A-Z with a greedy point-cloud distance (the $P recogniser idea), which ignores stroke order, direction and speed. A single straight stroke is an I. Confidence is a softmax over the letter distances.

Test (`node tests/air_writing_sim.mjs 1 30`): letters drawn from the templates with random stretch, slant, tilt, wobble and jitter, fed through the pen up/down logic with fake hand landmarks: **98% correct with light distortion (97 to 100% in the top 3), 88% with heavy distortion (97% in the top 3)**; 94 to 100% of the wrong letters are flagged for review. These are simulated drawings made from the same templates, so real handwriting in the air will be worse; check it with your own hand and say so in the report. Capital letters A-Z only; no digits.

## Document features (Compose tab)
- **Templates:** Meeting notes, Help request, Shopping list and Letter, each with ready-made sections (names in all six languages). While a template is active your words go into the current section; point with both hands (the `heading` gesture) or press *Next section* to move on. Empty sections are left out of the PDF.
- **Edit document:** retype any line, change it between heading / paragraph / bullet, move lines up and down, delete lines or add new ones, then press *Done*. The text becomes fixed (it is not translated again) and new gestures are added after it. Gesture recognition is paused while editing.
- **Auto-save:** the document, template position and language are saved in the browser after every change and restored when the page is opened again (same browser). *New / clear* starts a fresh document.

## Features combined from related projects
GestureDoc brings the main features of the reviewed repositories (see *Related work* below) together in one application:

| Feature | Taken from | In GestureDoc |
|---|---|---|
| Static hand signs from MediaPipe keypoints, CSV dataset, small classifier | Kazuhito00 / kinivi, nitingour1203 | Built-in rule-based gestures + trainable Random Forest / SVM / MLP, public keypoint dataset |
| Moving gestures from the fingertip path ("point history") | Kazuhito00 / kinivi | Point and draw a circle: clockwise = **speak** the document, anticlockwise = **space**; trained on their 5,296 real paths |
| Sign alphabet spelled letter by letter, shown as text | SignAssist, ThrisheiyanUK, prithvimk, ASMP_Project | Gesture type **letter**: letters join into a word (R A V I -> "Ravi"), `space` ends the word |
| Regional-language output | reeba212 (Gujarati), PranavAngrish (multi-language) | Document, preview, PDF and speech in English, Kannada, Hindi, Tamil, Telugu or Gujarati |
| Text and speech output | SignAssist, ThrisheiyanUK, PranavAngrish | Speak each word / the whole document in the chosen language, save as .txt, PDF |
| Two-hand signs | PranavAngrish (two-hand labels) | Two-hand commands and two-hand trainable gestures |
| Data-collection mode | Kazuhito00 / kinivi, ThrisheiyanUK | *Record* button (100 samples per gesture, one or two hands) |

## Architecture
| Layer | What it does | Files |
|---|---|---|
| Frontend (browser) | Webcam, MediaPipe Hand Landmarker (up to 2 hands, 21 landmarks each, left/right), data collection, training, live recognition, preview, PDF download, optional speech | `frontend/` |
| Backend (FastAPI) | Stores samples, trains/compares models, predicts gestures, organises tokens into a document, builds the PDF | `backend/` |
| Built-in gestures | Rule-based, no training: finger joint angles -> which fingers are up -> gesture, with a confidence score | `backend/rules.py` |
| ML | Two-hand 2D features (2 x 57 per hand + 2 presence flags + 3 relative-position values = 119), Random Forest vs SVM vs MLP, best model saved | `backend/ml.py` |
| Public dataset | 4,787 real MediaPipe hand samples (Apache-2.0), used for training and for testing the built-in gestures | `backend/datasets.py`, `datasets/` |
| Moving gestures | Index-fingertip path (16 positions, one every 40 ms) -> shape features (turning direction, signed area, path length) -> Random Forest trained on 5,296 real paths | `backend/motion.py` |
| NLP / organiser | Rule-based: removes repeated words, joins spelled letters into words, translates, builds sentences, headings and bullets | `backend/organizer.py` |
| Languages | Offline word list: English, Kannada, Hindi, Tamil, Telugu, Gujarati | `backend/translate.py` |
| PDF | ReportLab; Indian scripts with HarfBuzz text shaping (uharfbuzz) and the Nirmala UI / Noto fonts | `backend/pdfgen.py` |

Pipeline: Webcam Input -> Hand Detection and Landmark Extraction (both hands) -> Gesture Classification -> Text Conversion -> Information Organisation -> Document Generation -> PDF Download (optional text-to-speech from the recognised text).

## Setup (Ubuntu, Python 3.10+)
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python tools/download_model.py        # one time, needs internet (optional: the app falls back to Google's URL)
uvicorn backend.main:app --reload
```

## Setup (Windows, PowerShell; tested with Python 3.14)
Keep the project in a short path such as `C:\GestureDoc`. Windows limits paths to 260 characters by default, and a deep folder makes `pip` fail inside the venv.
```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe tools\download_model.py
.\venv\Scripts\python.exe -m uvicorn backend.main:app --port 8000
```
Open **http://localhost:8000** in Chrome or Edge and allow camera access (localhost is allowed without HTTPS).

Indian-language PDFs need a font with those letters. Windows already has one (Nirmala UI). On Ubuntu run `sudo apt install fonts-noto`, or put any font file at `fonts/<language code>.ttf` (for example `fonts/kn.ttf`). Speaking in an Indian language needs a voice for it on the computer (Windows: Settings > Time & language > Speech > Add voices); the page tells you if it is missing.

## Default gestures (work without training)
**One hand writes words, two hands give commands.** Either hand can be used for the one-hand gestures.

| Gesture | Hand shape | Output |
|---|---|---|
| open_palm | One hand open, all fingers up | Hello |
| thumbs_up | Thumb pointing up | Yes |
| thumbs_down | Thumb pointing down | No |
| peace | Index and middle finger up (V) | Thank you |
| point | Only the index finger up | Please |
| three | Index, middle and ring finger up | Help |
| ok_sign | Thumb and index tip touching, other fingers up | Okay |
| call_me | Thumb and little finger out | Call me |
| i_love_you | Thumb, index and little finger out | I love you |
| both_point | Both hands pointing | **heading** |
| both_peace | Both hands showing V | **bullet** |
| both_fists | Both hands closed in fists | **newline** |
| both_palms | Both hands open | **undo** |
| both_thumbs_down | Both thumbs down | **clear** |
| both_thumbs_up | Both thumbs up | **generate** PDF |
| circle_clockwise | One hand pointing, draw a circle clockwise in the air | **speak** the document |
| circle_counterclockwise | One hand pointing, draw a circle anticlockwise | **space** (ends a spelled word) |

Normal gestures need the hand to be still; while the pointing finger moves, only the circle gestures are recognised (the orange line on the camera shows the fingertip path). A single fist does nothing (rest position).

**Letters (sign alphabet):** add a gesture with type *letter* (for example label `isl_a`, letter `A`), record it (one or two hands, ISL letters often use both) and train. Letters are joined into one word until a word, a command or `space` comes: R, A, V, I -> "Ravi". Spelled words are not translated.

**Languages:** choose the document language in the Compose tab. Preview, PDF, text file and speech use it. Translation uses a fixed word list (the default words plus water, food, sorry, good, stop, come, home, friend, welcome); other words stay in English. Have a native speaker check the words for your report. The chip under the camera shows which fingers are seen as up (`T I M R P` = thumb, index, middle, ring, pinky), which helps when a gesture is not recognised. You can change the output text, add your own gestures, or restore the list with *Reset to default gestures*.

How the rules work: each finger is scored from 0 (curled) to 1 (extended) from the bend angle at its middle joint and whether its tip is further from the wrist than that joint; the thumb from how far its tip is from the index knuckle and the little-finger side of the palm. A gesture's confidence is the geometric mean of how well each finger matches the gesture's pattern. Thumbs up/down also need the thumb tip above/below every knuckle. The thresholds are at the top of `backend/rules.py`; they were checked against MediaPipe landmarks from real hand photos.

## How to use
1. **Compose & PDF** (quickest): mode *Built-in gestures*, tick *Recognise gestures* and show the gestures above. A gesture is accepted when it is held steadily (confidence and hold sliders); it fires once, and fires again after you lower your hands or show a different gesture. The gesture buttons are a backup for the demo.
2. **Gestures & data** (optional, for your own gestures or a better fit to your hand): choose a gesture, click *Record*, hold the hand shape (one or both hands) steady, about 100 samples. Vary distance and angle a little.
3. **Train**: click *Train model*. It compares Random Forest, SVM and MLP on a stratified 80/20 split and keeps the best. With *Include public dataset* ticked (default) it also learns open_palm, fist, point and ok_sign from 4,787 real hand samples, so it works even before you record anything. Take screenshots of the metrics and the confusion matrix for your report. Then choose mode *My trained model* in the Compose tab.
4. **Test built-in gestures on public dataset** (Train tab): runs the rule-based gestures on all 4,787 real samples and shows accuracy and a confusion matrix. **Test moving gestures (circles)** does the same for the fingertip-path classifier.
5. **Language, text, speech** (Compose tab): pick the language, *Speak document* or draw a clockwise circle to hear it, *Save as text* for a .txt file, *Generate PDF* for the PDF.

## Public dataset and results
Source: [kinivi/hand-gesture-recognition-mediapipe](https://github.com/kinivi/hand-gesture-recognition-mediapipe), the English fork of [Kazuhito00/hand-gesture-recognition-using-mediapipe](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe), Apache License 2.0. Details and class mapping in [datasets/README.md](datasets/README.md). The dataset stores x, y only (no depth), which is why the trained model uses 2D features.

| Test | Data | Result |
|---|---|---|
| Built-in rules, no training | all 4,787 public samples (2D only) | 86.8% (open 97.0%, OK 96.1%, point 80.8%, fist 80.0%) |
| Trained model, public data only | 80/20 split of 3,674 samples (capped at 1,000 per gesture) | MLP 98.9%, SVM 98.7%, Random Forest 98.2% |
| Built-in rules on our own webcam recordings | 100 open_palm + 100 thumbs_up | 100% |
| Moving gestures (Random Forest) | 80/20 split of 5,296 public fingertip paths | 99.8% (stop, clockwise, anticlockwise, move) |
| Moving gestures on simulated circles drawn in GestureDoc's own camera coordinates | 200 clockwise + 200 anticlockwise | 99% / 95% correct direction |

The built-in rules lose most on fists with the thumb sticking out (read as thumbs up) and on fingers pointing at the camera (they look short without depth); live use has depth, so it does better.

## Related work (repositories reviewed)
| Repository | Approach | Data we could use? |
|---|---|---|
| [Kazuhito00/hand-gesture-recognition-using-mediapipe](https://github.com/Kazuhito00/hand-gesture-recognition-using-mediapipe) | MediaPipe keypoints -> small MLP, CSV data collection | Yes: keypoint.csv (Open, Close, Pointer), Apache-2.0 |
| [kinivi/hand-gesture-recognition-mediapipe](https://github.com/kinivi/hand-gesture-recognition-mediapipe) | English fork of the above, adds OK | **Used**: keypoint.csv (same data + OK), Apache-2.0 |
| [nitingour1203/Real-time-Hand-Gesture-Recognition](https://github.com/nitingour1203/Real-time-Hand-Gesture-Recognition) | MediaPipe + TensorFlow + OpenCV | No: only a requirements file in the repo |
| [ajiteshgpt/SignAssist](https://github.com/ajiteshgpt/SignAssist) | ISL letters, Random Forest / SVM, text + speech | No: pickle file (can run code when loaded), no licence, ISL letters not in our vocabulary |
| [Addy0000/ASMP_Project](https://github.com/Addy0000/ASMP_Project) | Flask app, MediaPipe + Random Forest | No: pickle file, no licence |
| [prithvimk/Sign-Language-Detection](https://github.com/prithvimk/Sign-Language-Detection) | ISL to English text (work in progress) | No: no data files |
| [ThrisheiyanUK/Indian-Sign-Language-Recognition-System](https://github.com/ThrisheiyanUK/Indian-Sign-Language-Recognition-System) | 35 ISL classes, text + speech | No: collection scripts only, no data (MIT) |
| [reeba212/ISL-to-Gujrati](https://github.com/reeba212/ISL-to-Gujrati) | ISL to Gujarati text, Flask | No: trained model only, no licence |
| [PranavAngrish/DynamicIndianSignLanguageDetection](https://github.com/PranavAngrish/DynamicIndianSignLanguageDetection) | Static + dynamic ISL, translation + speech | No: trained models only, no licence |

GestureDoc differs from these by turning gestures into a structured document (headings, bullets, paragraphs) and a PDF, by using two-hand command gestures, and by offering built-in gestures that need no training.

## Tests
`python -m pytest -q tests` runs the backend end to end without a camera, using a 3D hand simulator (`tests/handsim.py`) that bends finger joints like a real hand: every built-in gesture from both hands at random angles, two-hand commands, training with one- and two-hand gestures, training with the public dataset and testing the built-in gestures on it, moving gestures (circles in both directions, still finger, circle with an open hand), spelled letters, all six languages (document and PDF), and adding new default gestures to a saved list.

## Known limits (state these honestly in the report)
- Moving gestures cover circles only (from the public fingertip-path dataset). Signs that need the whole hand to move (many dynamic ISL signs) would need a sequence model such as an LSTM: future work.
- The moving-gesture dataset's test split takes overlapping 16-step windows from the same recordings, so 99.8% is optimistic.
- No sign-alphabet dataset is included: the ISL repositories reviewed have no licence or only pickle files. Letters must be recorded by you.
- Translation is a fixed word list, not full sentence translation; word order follows the gestures.
- Built-in gestures are rule-based; a hand turned edge-on to the camera, or fingers hidden behind each other, can be misread. Recording and training your own data fixes this for your hand.
- Trained-model accuracy depends on your own recorded data; person, lighting and camera dependent.
- Test accuracy is measured on a random 80/20 split. Samples recorded in one session are very similar, so the score is optimistic compared with a new person or a new room.
- The public dataset covers only 4 gestures (open_palm, fist, point, ok_sign); the others need your own recordings for the trained model.
- Text organisation is rule-based, not a language model.
- Data is stored as JSON files in `data/` (no database); one user at a time.
