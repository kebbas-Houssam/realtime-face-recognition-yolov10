"""Entry point: python run.py --source 0  (webcam)  or  --source path/to/video.mp4"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from face_recog.realtime import main  # noqa: E402

if __name__ == "__main__":
    main()
