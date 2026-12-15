"""Face detection with a YOLOv10 face model (Ultralytics)."""
import cv2
from ultralytics import YOLO

DEFAULT_WEIGHTS = "weights/yolov10m-face.pt"


def load_detector(weights_path=DEFAULT_WEIGHTS):
    """Load the YOLOv10 face detection model."""
    return YOLO(weights_path)


def detect_faces(model, frame):
    """Return face boxes as (x1, y1, x2, y2) integer tuples.

    As in the original notebook, the BGR frame is converted to RGB before
    being passed to the model.
    """
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = model.predict(frame_rgb)
    boxes = []
    for result in results:
        if result.boxes is not None:
            for box in result.boxes.xyxy:
                x1, y1, x2, y2 = map(int, box.tolist())
                boxes.append((x1, y1, x2, y2))
    return boxes
