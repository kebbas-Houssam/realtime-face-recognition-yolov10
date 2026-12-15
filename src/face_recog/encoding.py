"""Face encodings (128-d embeddings) with the face_recognition library (dlib)."""
from pathlib import Path

import cv2
import face_recognition

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def encode_face_crop(frame, box):
    """Crop a detected face from a BGR frame and return its encoding, or None."""
    x1, y1, x2, y2 = box
    face_image = frame[y1:y2, x1:x2]
    if face_image.size == 0:
        return None
    face_image_rgb = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
    face_encodings = face_recognition.face_encodings(face_image_rgb)
    return face_encodings[0] if face_encodings else None


def load_known_faces(known_dir="known_faces"):
    """Load reference encodings from known_faces/<Person Name>/<images>.

    Returns (known_face_encodings, known_face_names), where
    known_face_encodings[i] is the list of encodings for known_face_names[i]
    (several reference images per person).
    """
    known_face_encodings = []
    known_face_names = []
    root = Path(known_dir)
    if not root.is_dir():
        return known_face_encodings, known_face_names

    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        person_encodings = []
        for image_path in sorted(person_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            image = face_recognition.load_image_file(str(image_path))
            encoding = face_recognition.face_encodings(image)
            if encoding:  # ensure a face was found in the reference image
                person_encodings.append(encoding[0])
        if person_encodings:
            known_face_encodings.append(person_encodings)
            known_face_names.append(person_dir.name)
    return known_face_encodings, known_face_names
