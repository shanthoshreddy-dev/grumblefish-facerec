"""
grumblefish_yunet_detect.py
==========================================
[PERF] Fast face-detect + crop + align, as a drop-in alternative to the
BiSeNet-segmentation backend in grumblefish_seg_detect.py, for use by
grumblefish_seg_preprocess.py's --backend flag.

WHY THIS EXISTS
----------------
Diagnosed on a real preprocessing run (490k-image CASIA-WebFace pass):
BiSeNet-ResNet18 at 512x512 was measured at ~3.6-3.8 img/s even with the
CoreML provider requested, because CoreML only accepts ~24% of the graph's
nodes (the 19-class parsing head has 6 Resize ops fed by dynamic
Shape/Gather/Cast chains -- a well-known ONNX Runtime CoreML fragmentation
pattern: https://github.com/microsoft/onnxruntime/issues/28022). Each of
those Resize ops forces a CoreML<->CPU tensor round-trip, so most of a
512x512x19-channel forward pass runs on CPU anyway, with extra marshalling
overhead on top -- sometimes slower than plain CPU-only execution would be.

The actual task grumblefish_seg_preprocess.py needs is much smaller than
"segment every pixel into 19 classes": it just needs one face box + 5
landmarks (for eye-based alignment) per image. YuNet (OpenCV Zoo,
https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
is purpose-built for exactly that: ~53k parameters (vs BiSeNet's ~10M),
~225KB weights (vs ~50MB), and no dynamic-shape ops to fragment against
CoreML/CPU -- so it's fast even CPU-only. Measured on this ONNX file, CPU,
single-thread: 320x320 input runs in ~2-3ms. That's roughly two orders of
magnitude faster per image than the BiSeNet forward pass was, which turns
this preprocessing pass from a CPU/ANE-fragmentation-bound problem into a
disk-I/O-bound one -- the ThreadPoolExecutor in seg_preprocess.py that reads/
decodes files becomes the actual bottleneck, not model inference.

TRADE-OFF, STATED PLAINLY
--------------------------
BiSeNet gives you a real per-pixel skin/eye/nose/mouth segmentation, so the
existing pipeline's "exactly one skin-toned connected component large enough
to count as a face" multi-face heuristic falls out of it almost for free.
YuNet gives you a face detector's bounding boxes + confidence + 5 landmarks
directly -- it does NOT give you a segmentation mask, so "multi-face"
detection here means "YuNet found more than one face box above the
confidence threshold", which is a different (and for this purpose, more
direct) signal, not a worse one. Alignment uses the same eye-landmark math
as the BiSeNet path (angle from eye-to-eye vector, scale from eye-to-eye
distance, recenter into the crop) so aligned output crops are geometrically
consistent between backends -- swapping --backend should not require
retraining downstream feature-extraction assumptions about face pose.

USAGE
-----
Single image:
    from grumblefish_yunet_detect import detect_and_align_face_yunet
    crop, n_faces = detect_and_align_face_yunet(img_rgb_uint8)

Batch (called by grumblefish_seg_preprocess.py's --backend yunet path):
    from grumblefish_yunet_detect import batch_detect_and_align_yunet
    results = batch_detect_and_align_yunet(list_of_raw_images, margin_frac)
    # -> list of (aligned_crop_or_None, n_faces_metric), same contract as
    #    grumblefish_seg_preprocess.py's _batch_detect_and_align()

NOTE ON "BATCH": YuNet's ONNX graph takes batch_size=1 (fixed) with
variable H/W -- there is no real multi-image batched forward pass here the
way there is for BiSeNet. batch_detect_and_align_yunet() still exists
(same call shape as the BiSeNet batch path, so seg_preprocess.py's dispatch
code doesn't need two different call conventions) but internally loops
per-image. This costs nothing in practice: each YuNet call is ~1-3ms, so
even N sequential calls per batch are still far cheaper than one BiSeNet
batched call was.
"""

import os
import numpy as np
import cv2

from typing import NamedTuple, Optional

INPUT_SIZE_HINT = 320   # YuNet accepts variable input size; images are
                         # resized so their longer side is this before
                         # detection (speed/accuracy tradeoff -- see
                         # DETECT_LONG_SIDE below). Landmarks are mapped
                         # back to original-image coordinates afterward.

DEFAULT_WEIGHTS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "seg_weights", "yunet_2026may.onnx")

# Same alignment constants as grumblefish_seg_detect.py, kept identical on
# purpose so aligned crops from either backend are geometrically consistent.
FACE_DETECT_MARGIN_FRAC = 0.35
TARGET_EYE_FRAC = 0.42

DETECT_LONG_SIDE = 320      # resize longer side to this before running YuNet
SCORE_THRESHOLD = 0.6       # YuNet confidence threshold (its own default)
NMS_THRESHOLD = 0.3
TOP_K = 20                  # generous headroom to reliably catch "2+ faces"


def _ensure_rgb_uint8(img: np.ndarray) -> np.ndarray:
    """Same defensive normalisation as grumblefish_seg_detect.py -- keep
    behavior identical across both backends for whatever raw dataset files
    throw at us (grayscale, RGBA, etc)."""
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    elif img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)
    return np.ascontiguousarray(img)


class _DetectorHolder(NamedTuple):
    detector: object
    weights_path: str


_holder: Optional[_DetectorHolder] = None


def _get_detector(weights_path: str = DEFAULT_WEIGHTS_PATH) -> _DetectorHolder:
    """
    Lazy-load + cache a single cv2.FaceDetectorYN instance (analogous to
    _get_session() in grumblefish_seg_detect.py). input_size is set
    per-call via detector.setInputSize() since it must match each image's
    actual (resized) dimensions -- cheap, no model reload involved.
    """
    global _holder
    if _holder is not None and _holder.weights_path == weights_path:
        return _holder
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"YuNet weights not found at {weights_path}.\n"
            f"Download once:\n"
            f"  mkdir -p {os.path.dirname(weights_path)}\n"
            f"  curl -L -o {weights_path} "
            f"https://github.com/opencv/opencv_zoo/raw/main/models/"
            f"face_detection_yunet/face_detection_yunet_2026may.onnx"
        )
    detector = cv2.FaceDetectorYN.create(
        weights_path, "", (320, 320),
        score_threshold=SCORE_THRESHOLD,
        nms_threshold=NMS_THRESHOLD,
        top_k=TOP_K,
    )
    print(f"[yunet_detect] Loaded {weights_path} (OpenCV DNN backend, CPU)")
    _holder = _DetectorHolder(detector=detector, weights_path=weights_path)
    return _holder


def _align_from_landmarks(img, bbox, landmarks, margin_frac, target_eye_frac):
    """
    Shared alignment math -- deliberately mirrors _batch_detect_and_align()
    in grumblefish_seg_preprocess.py / detect_and_align_face_seg() in
    grumblefish_seg_detect.py (angle from eye vector, scale from eye
    distance, recenter into crop) so output crops are consistent regardless
    of which backend produced the box/landmarks.

    bbox: [x, y, w, h] in ORIGINAL image coordinates.
    landmarks: (5,2) array [right_eye, left_eye, nose_tip, right_mouth,
               left_mouth] in ORIGINAL image coordinates (YuNet's own
               output order -- see opencv_zoo demo.py).
    """
    h, w = img.shape[:2]
    x, y, bw, bh = bbox
    mx, my = bw * margin_frac, bh * margin_frac
    x0, y0 = max(0, int(x - mx)), max(0, int(y - my))
    x1, y1 = min(w, int(x + bw + mx)), min(h, int(y + bh + my))
    if x1 <= x0 or y1 <= y0:
        return None
    crop = img[y0:y1, x0:x1]

    # landmarks[0] = right eye, landmarks[1] = left eye (YuNet convention)
    rx, ry = landmarks[0, 0] - x0, landmarks[0, 1] - y0
    lx, ly = landmarks[1, 0] - x0, landmarks[1, 1] - y0
    if lx > rx:  # normalise to image-left / image-right, same as seg backend
        lx, rx = rx, lx
        ly, ry = ry, ly
    dx, dy = rx - lx, ry - ly
    angle = np.degrees(np.arctan2(dy, dx))
    eye_dist = np.hypot(dx, dy)
    if eye_dist < 1e-3:
        return crop

    ch, cw = crop.shape[:2]
    target_dist = target_eye_frac * cw
    scale = float(np.clip(target_dist / eye_dist, 0.5, 2.0))
    cx, cy = (lx + rx) / 2.0, (ly + ry) / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    M[0, 2] += (cw * 0.5 - cx)
    M[1, 2] += (ch * 0.4 - cy)
    aligned = cv2.warpAffine(crop, M, (cw, ch), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return aligned


def _detect_raw(detector, img_rgb_uint8):
    """Run YuNet on one image, resizing to DETECT_LONG_SIDE for speed and
    mapping results back to original-image coordinates. Returns the raw
    (N,15) faces array in ORIGINAL coordinates (or None)."""
    h, w = img_rgb_uint8.shape[:2]
    scale = DETECT_LONG_SIDE / max(h, w)
    if scale < 1.0:
        rw, rh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    else:
        rw, rh = w, h
        scale = 1.0
    bgr = cv2.cvtColor(img_rgb_uint8, cv2.COLOR_RGB2BGR)
    if (rw, rh) != (w, h):
        bgr = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
    detector.setInputSize((rw, rh))
    _, faces = detector.detect(bgr)
    if faces is None:
        return None
    faces = faces.copy()
    faces[:, :14] /= scale  # bbox (4) + 5 landmarks (10) back to orig coords
    return faces


def detect_and_align_face_yunet(img_rgb_uint8: np.ndarray,
                                 margin_frac: float = FACE_DETECT_MARGIN_FRAC,
                                 weights_path: str = DEFAULT_WEIGHTS_PATH):
    """
    Single-image drop-in equivalent of detect_and_align_face_seg() in
    grumblefish_seg_detect.py. Returns (aligned_crop_rgb_uint8_or_None,
    n_faces_metric) -- same contract: crop is None unless exactly one face
    was found.
    """
    img_rgb_uint8 = _ensure_rgb_uint8(img_rgb_uint8)
    holder = _get_detector(weights_path)
    faces = _detect_raw(holder.detector, img_rgb_uint8)
    if faces is None:
        return None, 0
    n_faces = len(faces)
    if n_faces != 1:
        return None, n_faces
    bbox = faces[0, 0:4]
    landmarks = faces[0, 4:14].reshape(5, 2)
    aligned = _align_from_landmarks(img_rgb_uint8, bbox, landmarks, margin_frac, TARGET_EYE_FRAC)
    return aligned, n_faces


def batch_detect_and_align_yunet(raw_images: list, margin_frac: float = FACE_DETECT_MARGIN_FRAC,
                                  weights_path: str = DEFAULT_WEIGHTS_PATH) -> list:
    """
    Same call contract as grumblefish_seg_preprocess.py's
    _batch_detect_and_align(): takes a list of raw (already read, RGB
    uint8) images, returns a list of (aligned_crop_or_None, n_faces_metric)
    in the same order. See module docstring for why this loops internally
    instead of doing one batched forward pass -- at ~1-3ms/image, looping
    N YuNet calls is still far cheaper than the BiSeNet path's single
    batched call was.
    """
    if not raw_images:
        return []
    holder = _get_detector(weights_path)
    results = []
    for raw in raw_images:
        img = _ensure_rgb_uint8(raw)
        faces = _detect_raw(holder.detector, img)
        if faces is None:
            results.append((None, 0))
            continue
        n_faces = len(faces)
        if n_faces != 1:
            results.append((None, n_faces))
            continue
        bbox = faces[0, 0:4]
        landmarks = faces[0, 4:14].reshape(5, 2)
        aligned = _align_from_landmarks(img, bbox, landmarks, margin_frac, TARGET_EYE_FRAC)
        results.append((aligned, n_faces))
    return results


if __name__ == "__main__":
    import sys
    test_path = sys.argv[1] if len(sys.argv) > 1 else "test_face.jpg"
    if not os.path.isfile(test_path):
        print(f"Usage: python3 {sys.argv[0]} <path_to_test_image.jpg>")
        sys.exit(1)
    img = np.asarray(
        __import__("PIL.Image", fromlist=["Image"]).open(test_path).convert("RGB")
    )
    crop, n_faces = detect_and_align_face_yunet(img)
    print(f"n_faces={n_faces}, crop={'None' if crop is None else crop.shape}")
    if crop is not None:
        out_path = "yunet_smoke_test_output.jpg"
        cv2.imwrite(out_path, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        print(f"Saved aligned crop -> {out_path}")
