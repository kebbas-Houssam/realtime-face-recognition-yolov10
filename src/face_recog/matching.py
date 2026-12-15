"""Match a face encoding against the known people.

face_recognition.compare_faces computes the Euclidean distance between the
encodings and returns True when it is <= tolerance (library default: 0.6).
The first known person with at least one matching reference image wins.
"""
import face_recognition


def match_face(detected_encoding, known_face_encodings, known_face_names):
    """Return the matched name, or None if no known person matches."""
    for i, person_encodings in enumerate(known_face_encodings):
        matches = face_recognition.compare_faces(person_encodings, detected_encoding)
        if any(matches):
            return known_face_names[i]
    return None
