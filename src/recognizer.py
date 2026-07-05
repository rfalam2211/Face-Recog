"""
Face recognition engine using YuNet (detection) + SFace (recognition).

Both models are Apache 2.0 licensed and built into OpenCV — fully safe for
commercial use. Replaces the previous InsightFace (SCRFD + ArcFace) pipeline.

YuNet: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
SFace: https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import logging
import cv2
import numpy as np

METRIC = "cosine"  # distance metric
THRESHOLD = 0.363  # cosine distance threshold for SFace (will be tuned empirically)

# Model file paths (relative to project root)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_YUNET_MODEL = str(_PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx")
_SFACE_MODEL = str(_PROJECT_ROOT / "models" / "face_recognition_sface_2021dec.onnx")

_detector = None
_recognizer = None

logger = logging.getLogger(__name__)


def get_face_detector() -> cv2.FaceDetectorYN:
    """Lazily initialize and return the YuNet face detector."""
    global _detector
    if _detector is None:
        if not Path(_YUNET_MODEL).exists():
            raise FileNotFoundError(
                f"YuNet model not found at {_YUNET_MODEL}. "
                "Download from: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet"
            )
        # Input size will be set dynamically per image via setInputSize()
        _detector = cv2.FaceDetectorYN.create(
            model=_YUNET_MODEL,
            config="",
            input_size=(640, 640),
            score_threshold=0.4,
            nms_threshold=0.3,
            top_k=50,
        )
    return _detector


def get_face_recognizer() -> cv2.FaceRecognizerSF:
    """Lazily initialize and return the SFace face recognizer."""
    global _recognizer
    if _recognizer is None:
        if not Path(_SFACE_MODEL).exists():
            raise FileNotFoundError(
                f"SFace model not found at {_SFACE_MODEL}. "
                "Download from: https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface"
            )
        _recognizer = cv2.FaceRecognizerSF.create(
            model=_SFACE_MODEL,
            config="",
        )
    return _recognizer


@dataclass
class DetectedFace:
    """A face detected by YuNet with bounding box and raw detection data."""
    bbox: list[int]  # [x1, y1, x2, y2]
    confidence: float
    raw: np.ndarray  # Raw YuNet face data (14 values: bbox + landmarks + score)


@dataclass
class RecognitionResult:
    """Result of a recognition attempt."""
    name: str  # "unknown" if no match
    distance: Optional[float]
    matched: bool


def detect_faces(image: np.ndarray) -> list[DetectedFace]:
    """
    Detect all faces in *image* using YuNet.
    Automatically scales high-resolution images down (maintaining aspect ratio,
    with a maximum dimension of 640) to match the model's trained anchor scale
    and prevent false positives, overlapping bboxes, or missed detections.
    Returns a list of DetectedFace with bounding boxes and confidence scores.
    """
    detector = get_face_detector()
    h, w = image.shape[:2]
    
    # Scale down high-resolution images to match model's expected size range
    max_dim = 640
    scale = 1.0
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        
    if scale < 1.0:
        nw, nh = int(w * scale), int(h * scale)
        detection_image = cv2.resize(image, (nw, nh))
    else:
        detection_image = image
        nw, nh = w, h

    detector.setInputSize((nw, nh))

    ret, faces = detector.detect(detection_image)
    if faces is None:
        return []

    results = []
    for face in faces:
        face_coords = face.copy()
        if scale < 1.0:
            # Scale coordinates (bbox and landmarks) back to original image space
            face_coords[0:4] = face_coords[0:4] / scale
            face_coords[4:14] = face_coords[4:14] / scale

        x, y, fw, fh = int(face_coords[0]), int(face_coords[1]), int(face_coords[2]), int(face_coords[3])
        confidence = float(face_coords[-1])
        results.append(DetectedFace(
            bbox=[x, y, x + fw, y + fh],
            confidence=confidence,
            raw=face_coords,
        ))

    # Sort by face area (largest first)
    results.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
    return results


def extract_embedding(image: np.ndarray) -> Optional[np.ndarray]:
    """
    Detect the largest face in *image* and return its 128-d SFace embedding.
    Returns None if no face is found.
    """
    try:
        faces = detect_faces(image)
        if not faces:
            return None

        recognizer = get_face_recognizer()
        # Align and crop the face, then extract features
        aligned = recognizer.alignCrop(image, faces[0].raw)
        embedding = recognizer.feature(aligned)
        # Flatten to 1D and normalize
        embedding = embedding.flatten().astype(np.float32)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding
    except Exception as exc:
        logger.warning("extract_embedding error: %s", exc)
        return None


def extract_embedding_from_face(image: np.ndarray, face: DetectedFace) -> Optional[np.ndarray]:
    """
    Extract embedding for a specific detected face (used in gate scanner to
    avoid re-running detection for each face).
    """
    try:
        recognizer = get_face_recognizer()
        aligned = recognizer.alignCrop(image, face.raw)
        embedding = recognizer.feature(aligned)
        embedding = embedding.flatten().astype(np.float32)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding
    except Exception as exc:
        logger.warning("extract_embedding_from_face error: %s", exc)
        return None


def recognize_embedding(
    embedding: np.ndarray,
    known_embeddings: dict[str, np.ndarray],
    threshold: float = THRESHOLD,
) -> RecognitionResult:
    """
    Compare *embedding* against the gallery of *known_embeddings*.
    Returns the closest match (or 'unknown').
    Uses cosine distance: distance = 1 - cosine_similarity.
    """
    if not known_embeddings:
        return RecognitionResult(name="unknown", distance=None, matched=False)

    best_name = "unknown"
    best_dist = float("inf")

    for name, known_emb in known_embeddings.items():
        # Cosine distance
        known_flat = known_emb.flatten()
        emb_flat = embedding.flatten()
        norm = np.linalg.norm(emb_flat) * np.linalg.norm(known_flat)
        if norm == 0:
            continue
        dist = 1.0 - np.dot(emb_flat, known_flat) / norm
        if dist < best_dist:
            best_dist = dist
            best_name = name

    matched = best_dist < threshold
    return RecognitionResult(
        name=best_name if matched else "unknown",
        distance=best_dist if best_dist != float("inf") else None,
        matched=matched,
    )


def load_gallery_from_directory(
    photos_dir: str | Path,
) -> dict[str, np.ndarray]:
    """
    Batch-register all .jpg / .png photos in *photos_dir*.
    File names (without extension) become person names.
    """
    photos_dir = Path(photos_dir)
    gallery: dict[str, np.ndarray] = {}
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for path in photos_dir.glob(ext):
            name = path.stem
            img = cv2.imread(str(path))
            if img is None:
                print(f"  [WARN] Cannot read {path.name}")
                continue
            emb = extract_embedding(img)
            if emb is None:
                print(f"  [WARN] No face detected in {path.name}")
                continue
            gallery[name] = emb
            print(f"  [OK]   {name} -> embedding shape {emb.shape}")
    return gallery