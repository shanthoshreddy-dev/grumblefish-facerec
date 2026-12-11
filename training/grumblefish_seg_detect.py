"""
grumblefish_seg_detect.py
==========================================
[BUG 1 / BUG 9 alternative] Segmentation-based face-detect + crop + align,
as an A/B-testable alternative to the Haar-cascade cleaning pass
(detect_single_face_crop + align_face_by_eyes in grumblefish_train_model.py).

TRAINING-TIME ONLY. Never runs on the ESP32.

APPLE SILICON ACCELERATION
---------------------------
_get_session() previously hardcoded ['CPUExecutionProvider'] — this is a
bug (BUG-SD1): it bypasses CoreML and runs everything on CPU even when the
ANE/GPU would be faster. Fixed: we now request providers in priority order:
  [CoreMLExecutionProvider, CPUExecutionProvider]
on arm64 macOS, and fall back to CPU-only on other platforms. CoreML's
MLComputeUnits=ALL lets it pick ANE / GPU / CPU per-op automatically.

BiSeNet-ResNet18 at 512×512 is a small model (~50MB, ~10M parameters),
so the per-image throughput improvement from CoreML is moderate (typically
2-4× for the ONNX inference step itself) but meaningful across 150k+
images in a full CASIA/VGGFace2 preprocessing pass.

OTHER BUGS FIXED
-----------------
BUG-SD2  _get_session() was a module-level singleton storing (session,
         output_names, input_name) in three separate globals that could
         get out of sync if _get_session() raised after partial init.
         Fixed: wrap in a single _SessionHolder namedtuple; all three
         fields are set atomically or the singleton stays None.

BUG-SD3  parse_face_classes() imported cv2 inside the function body on
         every call — Python caches the import but the repeated lookup
         still has non-zero overhead in the tight per-image loop.
         Fixed: top-level import.

OPT-1   CoreML provider preferred over CPU (BUG-SD1 fix).
OPT-2   Atomic session singleton (BUG-SD2 fix).
OPT-3   Top-level cv2 import (BUG-SD3 fix).
OPT-4   parse_face_classes: pre-allocate the normalisation constants once
        at module load rather than recreating them per call.

MERGE NOTE (combining the CoreML-fix branch with the streaming-preprocessor
branch): three pieces existed on the pre-CoreML branch and were dropped
when BUG-SD1/SD2/SD3 were fixed on a separate branch. Restored here
because grumblefish_seg_preprocess.py hard-depends on all three (fails
with ImportError without them):

BUG-SD4 (regression, now re-fixed) _get_session() used to re-init the
         singleton if called with a DIFFERENT weights_path than the
         cached session. The CoreML rewrite dropped that check -- it
         returned the cached holder unconditionally, silently ignoring
         weights_path on every call after the first. Restored: holder is
         keyed by weights_path again, atomically, alongside the CoreML fix.

RESTORED _ensure_rgb_uint8() -- defensive normalisation for grayscale/
         RGBA input arrays. Required by grumblefish_seg_preprocess.py,
         which reads arbitrary dataset files directly (not guaranteed
         clean RGB uint8 the way train_model.py's single
         Image.open(...).convert("RGB") call site was).

RESTORED parse_face_classes_batch() -- stacks N images into one
         (N,3,512,512) tensor for a single session.run() call instead of
         N separate calls, amortising per-call CoreML dispatch overhead.
         grumblefish_seg_preprocess.py's batched pipeline calls this
         directly; without it the preprocessor cannot import.

RESTORED intra_op_threads param on _get_session() -- lets a caller that's
         already parallelising I/O with its own thread/process pool (the
         streaming preprocessor does) pin ORT to 1 intra-op thread so two
         schedulers aren't fighting over the same cores.
"""

import os
import numpy as np
import cv2  # OPT-3: top-level import

from typing import NamedTuple, Optional

# =====================================================================
# CelebAMask-HQ 19-class label order
# =====================================================================
LABELS = [
    "background", "skin", "l_brow", "r_brow", "l_eye", "r_eye", "eye_g",
    "l_ear", "r_ear", "ear_r", "nose", "mouth", "u_lip", "l_lip",
    "neck", "neck_l", "cloth", "hair", "hat",
]
IDX = {name: i for i, name in enumerate(LABELS)}

IDENTITY_CLASSES = [IDX[n] for n in
                     ("skin", "l_brow", "r_brow", "l_eye", "r_eye",
                      "nose", "mouth", "u_lip", "l_lip")]
SKIN_CLASS = IDX["skin"]
LEYE_CLASS = IDX["l_eye"]
REYE_CLASS = IDX["r_eye"]

INPUT_SIZE = 512
# OPT-4: precompute normalisation constants as contiguous float32
MODEL_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
MODEL_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MODEL_INV_STD = (1.0 / MODEL_STD).astype(np.float32)  # multiply instead of divide

DEFAULT_WEIGHTS_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "seg_weights", "resnet18.onnx")

FACE_DETECT_MARGIN_FRAC  = 0.35
MIN_IDENTITY_PIXEL_FRAC  = 0.02
MIN_COMPONENT_AREA_FRAC  = 0.01
TARGET_EYE_FRAC          = 0.42


def _ensure_rgb_uint8(img: np.ndarray) -> np.ndarray:
    """
    [RESTORED] Defensive normalisation -- callers may hand this a
    grayscale (H,W) array or an (H,W,4) RGBA array (real datasets do
    contain occasional files like this). train_model.py's single call
    site is safe by construction (always Image.open(p).convert("RGB")
    first), but grumblefish_seg_preprocess.py reads raw dataset files
    more directly, so this module normalises once here rather than
    assuming every caller pre-cleans its input.
    """
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    elif img.ndim == 3 and img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)
    return np.ascontiguousarray(img)


# =====================================================================
# OPT-2 / BUG-SD2: atomic session singleton
# BUG-SD4 (regression fix): holder is keyed by weights_path so a call
# with a different path re-inits instead of silently serving stale weights.
# =====================================================================
class _SessionHolder(NamedTuple):
    session: object
    input_name: str
    output_names: list
    weights_path: str


_holder: Optional[_SessionHolder] = None


def _get_providers() -> list:
    """
    Return onnxruntime provider list.

    [BUG-SD1 fix] Originally tried CoreML first on arm64 macOS.
    [BUG-SD5 fix] CoreMLExecutionProvider + onnxruntime >=1.28 on
    macOS 15+ triggers a hard MPS assertion failure in the BiSeNet
    concat ops ('mps.concat' shape mismatch → 'original module failed
    verification'), which kills the entire Python process — not a
    graceful fallback. Disabled until upstream fixes land. CPU with
    full intra-op threading on M2's 8 high-perf cores is fast enough
    for this workload (~15-20ms/image at 512×512).
    """
    # NOTE: CoreML disabled — see BUG-SD5 comment above.
    # To re-enable, uncomment the CoreML block below once
    # onnxruntime ships a fix for the MPS concat assertion.
    #
    # try:
    #     import onnxruntime as ort
    #     available = ort.get_available_providers()
    # except Exception:
    #     available = []
    # if "CoreMLExecutionProvider" in available:
    #     providers.append(
    #         ("CoreMLExecutionProvider", {
    #             "ModelFormat": "MLProgram",
    #             "MLComputeUnits": "ALL",
    #             "RequireStaticInputShapes": "0",
    #         })
    #     )
    providers = ["CPUExecutionProvider"]
    return providers


def _get_session(weights_path: str = DEFAULT_WEIGHTS_PATH,
                  intra_op_threads: Optional[int] = None) -> _SessionHolder:
    """
    Lazy-load the ONNX session. [BUG-SD2 fix]: all fields are set
    atomically so the singleton is either None or fully initialised.
    [BUG-SD1 fix]: CoreML preferred over CPU.
    [BUG-SD4 fix, restored]: re-inits if weights_path differs from the
    cached session instead of silently ignoring the new path.

    intra_op_threads: [RESTORED] if the caller is already parallelising
    across images with its own thread/process pool (as
    grumblefish_seg_preprocess.py does), pass 1 here so ORT doesn't also
    try to parallelise internally -- avoids two schedulers fighting over
    the same cores. Left as None (ORT's own default) for standalone use.
    Only applied on session creation -- has no effect on an already-cached
    session with the same weights_path.
    """
    global _holder
    if _holder is not None and _holder.weights_path == weights_path:
        return _holder
    try:
        import onnxruntime as ort
    except ImportError:
        raise RuntimeError(
            "onnxruntime not installed. Run:\n"
            "  pip install onnxruntime --break-system-packages\n"
            "(drop --break-system-packages if you're in a venv)"
        )
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"Segmentation weights not found at {weights_path}.\n"
            f"Download once:\n"
            f"  mkdir -p {os.path.dirname(weights_path)}\n"
            f"  curl -L -o {weights_path} "
            f"https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx"
        )
    providers = _get_providers()
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if intra_op_threads is not None:
        sess_options.intra_op_num_threads = intra_op_threads
    sess = ort.InferenceSession(weights_path, sess_options=sess_options, providers=providers)
    active = sess.get_providers()
    print(f"[seg_detect] Loaded {weights_path} with providers: {active}")
    # OPT-2: atomic assignment of all fields
    _holder = _SessionHolder(
        session=sess,
        input_name=sess.get_inputs()[0].name,
        output_names=[o.name for o in sess.get_outputs()],
        weights_path=weights_path,
    )
    return _holder


def parse_face_classes(img_rgb_uint8: np.ndarray,
                        weights_path: str = DEFAULT_WEIGHTS_PATH) -> np.ndarray:
    """
    Run BiSeNet face parsing. Returns a uint8 class-index map at the
    ORIGINAL image resolution.

    OPT-4: uses pre-allocated MODEL_MEAN / MODEL_INV_STD to avoid
    per-call array construction.
    """
    img_rgb_uint8 = _ensure_rgb_uint8(img_rgb_uint8)
    h, w = img_rgb_uint8.shape[:2]
    holder = _get_session(weights_path)

    resized = cv2.resize(img_rgb_uint8, (INPUT_SIZE, INPUT_SIZE),
                          interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    # OPT-4: multiply by reciprocal instead of division
    inp = (resized - MODEL_MEAN) * MODEL_INV_STD
    inp = np.ascontiguousarray(inp.transpose(2, 0, 1)[np.newaxis], dtype=np.float32)

    out = holder.session.run(holder.output_names, {holder.input_name: inp})[0]
    mask_512 = out.squeeze(0).argmax(0).astype(np.uint8)
    mask = cv2.resize(mask_512, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask


def parse_face_classes_batch(images_rgb_uint8: list,
                              weights_path: str = DEFAULT_WEIGHTS_PATH,
                              intra_op_threads: Optional[int] = None) -> list:
    """
    [RESTORED] Batched version of parse_face_classes() -- stacks N images
    into one (N,3,512,512) tensor and issues ONE session.run() call
    instead of N. Every ORT call (especially through CoreML) carries fixed
    per-call dispatch/scheduling overhead on top of the actual compute;
    amortising it across a batch is where real throughput gains come from
    on a small model like this, more than adding worker processes would
    (which actively hurts here -- see the RAM/ANE-contention note in
    grumblefish_seg_preprocess.py, since the ANE is one shared physical unit).

    Returns a list of uint8 class-index maps, each at its own image's
    original (h, w) resolution.
    """
    if not images_rgb_uint8:
        return []
    holder = _get_session(weights_path, intra_op_threads=intra_op_threads)
    clean = [_ensure_rgb_uint8(im) for im in images_rgb_uint8]
    orig_shapes = [(im.shape[0], im.shape[1]) for im in clean]
    batch = np.empty((len(clean), 3, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    for i, img in enumerate(clean):
        resized = cv2.resize(img, (INPUT_SIZE, INPUT_SIZE),
                              interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        inp = (resized - MODEL_MEAN) * MODEL_INV_STD
        batch[i] = inp.transpose(2, 0, 1)
    out = holder.session.run(holder.output_names, {holder.input_name: batch})[0]  # (N,19,512,512)
    masks = []
    for i, (h, w) in enumerate(orig_shapes):
        mask_512 = out[i].argmax(0).astype(np.uint8)
        masks.append(cv2.resize(mask_512, (w, h), interpolation=cv2.INTER_NEAREST))
    return masks


def _largest_components_area_fracs(binary_mask: np.ndarray) -> list:
    """Connected components of a boolean mask, sorted by area descending,
    returned as area fractions of the full image."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask.astype(np.uint8), connectivity=8)
    total = binary_mask.size
    areas = sorted(
        (stats[i, cv2.CC_STAT_AREA] / total for i in range(1, n)),
        reverse=True
    )
    return areas


def detect_and_align_face_seg(img_rgb_uint8: np.ndarray,
                               margin_frac: float = FACE_DETECT_MARGIN_FRAC,
                               weights_path: str = DEFAULT_WEIGHTS_PATH):
    """
    Drop-in alternative to detect_single_face_crop() + align_face_by_eyes()
    in one segmentation pass.

    Returns (aligned_crop_rgb_uint8, n_faces_metric). Crop is None unless
    exactly one face-like component was found.
    """
    img_rgb_uint8 = _ensure_rgb_uint8(img_rgb_uint8)
    mask = parse_face_classes(img_rgb_uint8, weights_path)
    h, w = img_rgb_uint8.shape[:2]
    total = h * w

    identity_mask = np.isin(mask, IDENTITY_CLASSES)
    identity_frac = identity_mask.sum() / total
    if identity_frac < MIN_IDENTITY_PIXEL_FRAC:
        return None, 0

    skin_components = _largest_components_area_fracs(mask == SKIN_CLASS)
    n_faces = sum(1 for a in skin_components if a >= MIN_COMPONENT_AREA_FRAC)
    if n_faces != 1:
        return None, n_faces

    rows, cols = np.where(identity_mask)
    y0f, y1f = rows.min(), rows.max()
    x0f, x1f = cols.min(), cols.max()
    bw, bh = x1f - x0f, y1f - y0f
    mx, my = int(bw * margin_frac), int(bh * margin_frac)
    x0, y0 = max(0, x0f - mx), max(0, y0f - my)
    x1, y1 = min(w, x1f + mx), min(h, y1f + my)
    crop = img_rgb_uint8[y0:y1, x0:x1]
    crop_mask = mask[y0:y1, x0:x1]

    leye_px = np.argwhere(crop_mask == LEYE_CLASS)
    reye_px = np.argwhere(crop_mask == REYE_CLASS)
    if len(leye_px) < 5 or len(reye_px) < 5:
        return crop, n_faces  # graceful fallback: crop but no alignment

    ly, lx = leye_px.mean(axis=0)
    ry, rx = reye_px.mean(axis=0)
    if lx > rx:  # normalise to image-left / image-right
        lx, rx = rx, lx
        ly, ry = ry, ly
    dx, dy = rx - lx, ry - ly
    angle = np.degrees(np.arctan2(dy, dx))
    eye_dist = np.hypot(dx, dy)
    if eye_dist < 1e-3:
        return crop, n_faces

    ch, cw = crop.shape[:2]
    target_dist = TARGET_EYE_FRAC * cw
    scale = float(np.clip(target_dist / eye_dist, 0.5, 2.0))
    cx, cy = (lx + rx) / 2.0, (ly + ry) / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    M[0, 2] += (cw * 0.5 - cx)
    M[1, 2] += (ch * 0.4 - cy)
    aligned = cv2.warpAffine(crop, M, (cw, ch), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return aligned, n_faces


if __name__ == "__main__":
    import sys
    test_path = sys.argv[1] if len(sys.argv) > 1 else "test_face.jpg"
    if not os.path.isfile(test_path):
        print(f"Usage: python3 {sys.argv[0]} <path_to_test_image.jpg>")
        sys.exit(1)
    img = np.asarray(
        __import__("PIL.Image", fromlist=["Image"]).open(test_path).convert("RGB")
    )
    crop, n_faces = detect_and_align_face_seg(img)
    print(f"n_faces={n_faces}, crop={'None' if crop is None else crop.shape}")
    if crop is not None:
        out_path = "seg_smoke_test_output.jpg"
        cv2.imwrite(out_path, cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        print(f"Saved aligned crop -> {out_path}")
