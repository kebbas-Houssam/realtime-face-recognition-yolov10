"""Real-time loop: webcam or video file -> detect -> encode -> match -> draw."""
import argparse

import cv2

from .detection import DEFAULT_WEIGHTS, detect_faces, load_detector
from .encoding import encode_face_crop, load_known_faces
from .matching import match_face

GREEN = (0, 255, 0)


def blur_box(frame, box):
    x1, y1, x2, y2 = box
    roi = frame[y1:y2, x1:x2]
    if roi.size:
        k = max(31, (min(roi.shape[:2]) // 2) | 1)
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)


def process_frame(frame, model, known_face_encodings, known_face_names, blur_unknown=False):
    """Annotate recognised faces in place (green box + name).

    Unrecognised faces are left unannotated, as in the original notebook.
    With blur_unknown=True they are blurred and labelled "Person"
    (used to anonymise bystanders in demo media).
    """
    for box in detect_faces(model, frame):
        x1, y1, x2, y2 = box
        encoding = encode_face_crop(frame, box)
        name = None
        if encoding is not None:
            name = match_face(encoding, known_face_encodings, known_face_names)
        if name is None:
            if blur_unknown:
                blur_box(frame, box)
                name = "Person"
            else:
                continue
        cv2.putText(frame, name, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, GREEN, 1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
    return frame


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", default="0",
                   help="webcam index (e.g. 0) or path to a video file (default: 0)")
    p.add_argument("--weights", default=DEFAULT_WEIGHTS, help="YOLOv10 face weights")
    p.add_argument("--known", default="known_faces", help="folder of reference faces")
    p.add_argument("--output", default=None, help="optional path of an output .mp4")
    p.add_argument("--no-display", action="store_true", help="do not open a window")
    p.add_argument("--blur-unknown", action="store_true",
                   help="blur unrecognised faces and label them 'Person'")
    return p.parse_args()


def main():
    args = parse_args()
    model = load_detector(args.weights)
    known_face_encodings, known_face_names = load_known_faces(args.known)
    print(f"Loaded {len(known_face_names)} known people from '{args.known}'.")

    source = int(args.source) if args.source.isdigit() else args.source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")

    writer = None
    if args.output:
        w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(capture.get(cv2.CAP_PROP_FPS)) or 25
        writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    try:
        while capture.isOpened():
            ret, frame = capture.read()
            if not ret:
                break
            process_frame(frame, model, known_face_encodings, known_face_names,
                          blur_unknown=args.blur_unknown)
            if writer:
                writer.write(frame)
            if not args.no_display:
                cv2.imshow("Face recognition (q to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        capture.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
