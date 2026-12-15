# Real-time Face Recognition with YOLOv10

![Demo: real-time recognition on a MacBook webcam](docs/demo.gif)

Measured on an Apple M1 Pro laptop (CPU only, webcam at 1920×1080, live preview window open): **4.039 FPS** end to end (detection + encoding + matching + drawing; 82 frames in 20.057 s). The GIF is a 10 s excerpt of that run and plays at real speed.

| | | |
|---|---|---|
| ![Still 1](docs/still_1.jpg) | ![Still 2](docs/still_2.jpg) | ![Still 3](docs/still_3.jpg) |

## Problem

Identify known people in a live camera feed or a video. Generic face recognition pipelines often use slow or fragile detectors; here a **YOLOv10 face detector** finds faces quickly and robustly, and a **128-d face embedding** (dlib, via `face_recognition`) decides *who* each face is by comparing it with a small set of reference photos.

## Pipeline

```mermaid
flowchart LR
    A[Camera frame] --> B[YOLOv10 face detection]
    B --> C[Face crop]
    C --> D[Encoding<br/>128-d embedding]
    D --> E[Match against<br/>known faces]
    E --> F[Label + box]
```

| Step | Module |
|---|---|
| Face detection (YOLOv10m-face) | [`src/face_recog/detection.py`](src/face_recog/detection.py) |
| Face crop + encoding | [`src/face_recog/encoding.py`](src/face_recog/encoding.py) |
| Matching | [`src/face_recog/matching.py`](src/face_recog/matching.py) |
| Real-time loop (webcam / video) | [`src/face_recog/realtime.py`](src/face_recog/realtime.py) |

## How matching works

1. Each person in `known_faces/<Name>/` has one or more reference photos; each photo is turned into a 128-d encoding.
2. For every face detected by YOLOv10, the crop is encoded the same way.
3. `face_recognition.compare_faces` computes the **Euclidean distance** between the detected encoding and each reference encoding of a person, and counts a match when the distance is **≤ 0.6** (the library's default tolerance, used unchanged).
4. People are checked in order; the **first person with at least one matching reference photo** gives the label. A face that matches nobody is not labelled.

## Results

Measured in the original Colab notebook (Google Colab, **NVIDIA T4 GPU**), on a test video of 421 frames at an input size of 384×640:

| Metric (YOLOv10m-face detection only) | Value |
|---|---|
| Inference time per frame, median | 17.0 ms |
| Inference time per frame, range | 13.8 ms – 114.8 ms (the maximum is the first, warm-up frame) |
| Preprocess time per frame, range | 1.5 ms – 12.0 ms |
| Postprocess time per frame, range | 0.4 ms – 90.1 ms |

These timings cover detection only. They do not include face encoding or matching. For an end-to-end figure on CPU, see the measurement under the demo above. No recognition accuracy was measured.

Recognition fails at strong head rotation (profile view); those frames fall back to 'Person' and are blurred.

## How to run

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt   # face_recognition needs dlib (CMake + a C++ compiler)

# YOLOv10 face weights (from akanametov/yolo-face)
mkdir -p weights
wget -O weights/yolov10m-face.pt https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov10m-face.pt
```

1. **Add known faces**: create `known_faces/<Name>/` and put photos of that person inside (see [`known_faces/README.md`](known_faces/README.md)).
2. **Run on the webcam**:
   ```bash
   python run.py --source 0
   ```
3. **Run on a video** and save the annotated result:
   ```bash
   python run.py --source path/to/video.mp4 --output output.mp4
   ```

Options: `--weights`, `--known`, `--no-display`, and `--blur-unknown` (blur unrecognised faces and label them "Person", for anonymised demos). Press `q` to quit.

## Privacy

This repository contains **no biometric data**: no reference photos, no face encodings, and no names of real people. `known_faces/` is git-ignored. The demo shows only the author. Only use photos of people who have given their consent, and follow the applicable data protection rules (e.g. GDPR) when you deploy face recognition.

## Tech stack

Python · [Ultralytics](https://github.com/ultralytics/ultralytics) YOLOv10 · [YOLOv10m-face weights](https://github.com/akanametov/yolo-face) · [face_recognition](https://github.com/ageitgey/face_recognition) (dlib) · OpenCV · NumPy

## Author

**Mohammed Houssameddine Kebbas** — ESI Sidi Bel Abbès (École Supérieure en Informatique)

## License

[MIT](LICENSE)
