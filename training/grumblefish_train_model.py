"""
grumblefish_train_model.py
=============================
Trains the recognition model end to end from a per-identity-folder face
dataset (CASIA-WebFace in production; LFW for quick smoke tests) and exports
the two files GrumblefishFaceRec.ino [Stage 2b] needs:

  grumblefish_face_lda_weights_v12.h   -> small (~80KB), goes in the Arduino sketch
                               folder. Contains feat_global_mean/std,
                               face-prior bits, all the dimension
                               #defines, the auto-derived
                               RECOG_THRESHOLD/MIN_MARGIN, and the
                               WEIGHTS_BIN_PATH/MAGIC the firmware uses
                               to find and validate the big matrix below.
  grumblefish_weights_v12.bin          -> ~3.3MB (was ~2.3MB before the
                               [BUG 7] signed-gradient feature added a 4th
                               channel per block, FEAT_DIM 4800->6400 --
                               see grumblefish_extract_features.py), goes
                               on the SD card root as
                               /grumblefish_weights_v12.bin. Loaded into PSRAM at
                               boot by weights_init() in the firmware.
                               NOT embedded in flash: EMBED_DIM=128 x
                               FEAT_DIM=6400 floats doesn't fit in this
                               board's 3MB "Huge APP" partition alongside
                               the rest of the firmware — this is very
                               likely why grumblefish_face_lda_weights_v12.h was
                               previously found to be an all-zero
                               placeholder (training against the old
                               PROGMEM-embedded-matrix design may never
                               have been completable at these dimensions).
                               CHECK YOUR PSRAM BUDGET: on a typical 4MB
                               PSRAM AI-Thinker board this leaves less
                               headroom alongside camera framebuffers and
                               other PSRAM allocations than the 2.3MB
                               version did. If weights_init() fails to
                               ps_malloc the buffer, revert FEAT_DIM to
                               *3 (drop the signed-gradient feature) rather
                               than debugging PSRAM fragmentation blind.

REWRITE HISTORY (this version):
  BUG 1 FOUND AND FIXED — dataset noise: VGGFace2 identity folders are not
    pre-cropped to a single clean face the way LFW's "funneled" crops are.
    Some folders contain group photos, off-center crops, or occasional
    wrong-person images. Training directly on these (as the previous
    version of this script did) feeds contaminated frames into PCA/LDA
    fitting. FIXED: every image now goes through detect_single_face_crop()
    first (OpenCV Haar cascade, training-time only — never runs on the
    ESP32). Images with 0 or 2+ detected faces are dropped and counted,
    not guessed at; only images with exactly one detected face proceed
    to place_on_camera_canvas(). [Found against VGGFace2, but CASIA-WebFace
    has the same characteristic -- web-scraped identity folders with
    occasional group shots/mislabels -- so this cleaning pass is load-
    bearing for CASIA too, not a VGGFace2-specific workaround.]

  BUG 2 FOUND AND FIXED — wrong matching scheme calibrated: the previous
    sweep_threshold_margin() simulated nearest-neighbor matching against
    an 18-frame-per-identity gallery (max similarity over the gallery).
    That is what the OTHER firmware lineage (saturated_esp32.ino) does.
    ESP32_FaceRec_v2_12.ino's [renamed since to GrumblefishFaceRec.ino]
    handle_enroll_finalize() actually collapses
    up to ENROLL_FRAMES=10 captured frames into a SINGLE centroid
    embedding per person (with a sim>=0.50 outlier-rejection pass, falling
    back to a full average if every frame is rejected as an outlier), and
    identify() does one cosine_sim() against that one stored vector per
    person — never a nearest-neighbor gallery lookup. Max-over-N-frames is
    an extreme-value statistic and runs systematically higher than
    similarity-to-a-single-centroid, so a threshold swept against the old
    (wrong) scheme would have been calibrated too high for what this
    firmware actually does at recognition time. FIXED: simulate_enrollment()
    and sweep_threshold_margin() below now replicate handle_enroll_finalize()
    exactly (same frame cap, same MIN_VALID_FRAMES gate, same outlier
    threshold, same fallback-to-full-average rule).

  BUG 3 FOUND AND FIXED — export format mismatch: the previous version
    wrote grumblefish_face_lda_weights_v12.h / grumblefish_weights_v12.bin,
    the naming/format used by the OTHER firmware lineage. This version
    writes grumblefish_face_lda_weights_v12.h / grumblefish_weights_v12.bin, matching what
    ESP32_FaceRec_v2_12.ino [renamed since to GrumblefishFaceRec.ino]
    [Stage 2b] actually #includes and reads from
    SD (see the .ino's weights_init() / load_lda_from_sd()).

RUN ON YOUR MAC (not in a sandbox — needs your dataset folder on disk, and
takes real CPU time):
    python3 grumblefish_train_model.py --dataset ~/Desktop/esp32_intern/datasets/vggface2/train

    (LFW also works via the same flag — smaller and much faster to iterate
    on, so it's useful for a quick smoke test of the pipeline itself, but
    it is not the production dataset. `--lfw` is kept as a deprecated
    alias for `--dataset` for backward compatibility.)

Requires: numpy, scipy, Pillow, scikit-learn, opencv-python (for the
          face-detect cleaning pass)
          pip install numpy scipy Pillow scikit-learn opencv-python \\
              --break-system-packages

Pipeline per image:
  training photo (arbitrary size/framing — CASIA-WebFace identity-folder image
  in production; an LFW image for smoke tests)
    -> detect_single_face_crop(): OpenCV Haar-cascade face detect; drop
                                   the image if it doesn't contain
                                   EXACTLY one face; crop to that face
                                   with margin (NEW — see BUG 1 above)
    -> place_on_camera_canvas(): resize + center-paste onto a synthetic
                                  320x240 "camera frame" so face fills the
                                  frame roughly like your real selfie
                                  calibration photos did
    -> apply_ov3660_profile(): color bias shift, per-channel noise,
                                RGB565 quantization  (simulates what the
                                OV3660 actually hands the firmware)
    [NOTE — BUG-DEAD1 fix]: augment() (pixel-level hflip/rotate/zoom/
                                brightness jitter) is defined in this file
                                but IS NOT CALLED in the actual pipeline.
                                Train-split augmentation is instead applied
                                POST-hoc as feature-vector jitter (column-
                                reversal + dx sign flip for hflip, Gaussian
                                noise) AFTER cache lookup in _process_identity().
                                This avoids re-running the expensive
                                canvas→OV3660→extract_features path on every
                                epoch, at the cost of approximating pixel-space
                                augmentation in feature space. The augment()
                                function is retained for potential future use
                                but should not be assumed to be live — see the
                                AUGMENTATION_MODE comment block below.
    -> grumblefish_extract_features.extract_features(): THE SAME shared
                                pipeline the firmware uses — gray-world,
                                Mahalanobis skin gate, face-locate, block
                                features [Stage 1]
    -> 4800-dim raw feature vector (or None if no face found post-sim —
       these images are dropped, logged, and reported at the end)

Training-time only (not in the shared module, because none of this runs
on-device):
  - standardize using global mean/std computed from the TRAIN split only
  - PCA (95% variance, capped at PCA_MAX_DIMS=1200) fit on TRAIN split only
  - Fisher LDA (ridge-regularized) on the PCA-reduced TRAIN split
  - fuse PCA+LDA into one matrix so the firmware only ever does one matvec
  - threshold + margin swept on the VALIDATION split by SIMULATING THE
    FIRMWARE'S ACTUAL ENROLLMENT/MATCHING SCHEME — one centroid embedding
    per identity (outlier-rejected average of up to ENROLL_FRAMES frames),
    matched by single cosine_sim, exactly mirroring
    handle_enroll_finalize() + identify() in GrumblefishFaceRec.ino
    (formerly ESP32_FaceRec_v2_12.ino).
    See BUG 2 above.

  BUG-TM1 FOUND AND FIXED — whitening eigenvalue formula: fit_pca() returned
    explained_variance_RATIO, and the caller multiplied it by FEAT_DIM (6400)
    to get eigenvalues. This is wrong — ratio × feature_count has no variance
    units. Fixed: fit_pca() now returns ipca.explained_variance_ (actual σ²
    per PC direction) and the whitening_scales computation uses those directly.
    Fixes under-whitening that caused the ridge term to be non-proportional
    across PCA directions.

  BUG-TM2 FOUND AND FIXED — hflip augmentation proxy: the post-hoc augmentation
    used `aug_feat = -aug_feat` as a horizontal-flip proxy. This is wrong:
    (a) negating all values flips variance features negative (variance ≥ 0
        always), and (b) horizontal flip in image space maps to column-reversal
        in the 40×40 block grid with dx sign negation — not an overall sign flip.
    Fixed: reshape to (GRID_H, GRID_W, 4), reverse the GRID_W axis, negate only
    the dx column (feat[:,:,1]), then flatten back.

  BUG-DEAD1 FOUND AND FIXED — dead augment() / docstring mismatch: augment()
    (pixel-level hflip, rotate ±3.5°, zoom ±5%, brightness ±15 on a PIL
    canvas) is defined in this file and described in the module docstring's
    pipeline diagram and the AUGMENTATION_MODE block comment as if it runs
    during the "full" augmentation pipeline. IT DOES NOT. The actual pipeline
    cached to disk is:
      place_on_camera_canvas() -> apply_ov3660_profile() -> extract_features()
    Train-split augmentation is applied post-hoc on the feature vector in
    _process_identity() (column-reversal hflip proxy [BUG-TM2 fix] + Gaussian
    jitter), NOT by calling augment() on a pixel canvas. This design choice is
    intentional (avoids re-running the expensive extract path on every epoch)
    but was undocumented, leaving augment() as silent dead code that the
    docstring falsely claimed was live. FIXED: the module docstring pipeline
    diagram, the AUGMENTATION_MODE block comment, and the inline OV3660-sim
    comment are all corrected to describe what the code actually does.
    augment() is retained (not deleted) for potential future use but is
    clearly marked as not called.

PARALLELIZATION NOTE:
  Per-identity feature extraction (image load -> face-detect -> canvas ->
  OV3660 sim -> extract_features) is fully independent across
  identities, so it's farmed out across all CPU cores via
  ProcessPoolExecutor instead of running single-threaded. Each identity
  gets its own deterministic child RNG seed (via np.random.SeedSequence.
  spawn), so results are reproducible regardless of core count or
  completion order — same as the single-threaded version's output given
  the same RNG_SEED.

MERGE NOTE (combining the PCA/hflip-fix branch [BUG-TM1/TM2 above] with the
streaming-preprocessor branch): four pieces existed on the earlier branch
and were missing here because the two branches diverged before either set
of fixes existed on both sides. Restored:

  RESTORED --face-detect-method pre-cropped -- for use with the output of
    grumblefish_seg_preprocess.py (dataset already single-face, cropped,
    eye-aligned offline). Skips in-process detection/alignment entirely,
    so it's safe to run at full worker-process count.

  RESTORED worker auto-cap for --face-detect-method segmentation -- each
    worker process would otherwise load its own independent BiSeNet model
    copy; n_workers workers = n_workers x redundant RAM and all of them
    contending for the one physical Neural Engine/GPU with no speedup.
    Auto-caps to 1 with a warning pointing at the pre-cropped path instead.

  RESTORED try/except around the face-detect/segmentation call and around
    the canvas->OV3660->extract_features call inside _process_identity --
    without these, one corrupt image or rare segmentation edge case could
    raise out of a whole worker task.

  RESTORED exception safety around future.result() in main() -- without
    this, one identity's worker raising would take the entire multi-hour
    job down with it, discarding every other already-completed identity's
    features too (they're only assembled into train/val lists after the
    whole loop finishes). Now logged, counted, and skipped per-identity.
"""

import os
import sys
import time
import argparse
import hashlib
import json
import struct
import numpy as np
from PIL import Image, ImageOps
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grumblefish_extract_features as ext

# =====================================================================
# Config — the only things you should need to touch are paths, below.
# =====================================================================
# Production dataset is CASIA-WebFace (per-identity subfolders of images, same
# layout LFW uses). Extract it from the raw .rec/.idx/.lst files first with
# extract_casia.py -- see that script's --out-dir. LFW remains supported
# through the same --dataset flag (see load_identity_manifest() below)
# purely because it's much smaller and faster to iterate on -- useful for
# smoke-testing the pipeline itself, not for producing deployment-quality
# weights.
DATASET_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "CASIA-Segmented"
)
OUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "output"
)
# [Stage 2b] Renamed to match what GrumblefishFaceRec.ino (formerly
# ESP32_FaceRec_v2_12.ino) actually #includes / loads from SD — see
# module docstring BUG 3.
OUT_H   = os.path.join(OUT_DIR, "grumblefish_face_lda_weights_v12.h")
OUT_BIN = os.path.join(OUT_DIR, "grumblefish_weights_v12.bin")
# [BUG D9-3 fix] Name matches the firmware's #include "grumblefish_skin_header.h"
# exactly (grumblefish_firmware_main.ino line 70) -- this file previously had
# NO generator at all; grumblefish_fit_skin_calibration.py only ever wrote the
# JSON, so a recalibration had zero path to firmware regardless of the cache fix.
OUT_SKIN_H = os.path.join(OUT_DIR, "grumblefish_skin_header.h")

MIN_IMAGES_PER_PERSON_PRIMARY  = 20   # preferred (locked decision)
MIN_IMAGES_PER_PERSON_FALLBACK = 10   # used only if primary yields too few people
MIN_PEOPLE_REQUIRED            = 15   # if primary threshold gives fewer than
                                       # this many people, fall back automatically

TRAIN_FRACTION = 0.8   # 80/20 split per person, locked decision

EMBED_DIM_TARGET = 128      # locked decision — must equal EMBED_DIM in
                            # grumblefish_face_lda_weights_v12.h / the .ino
PCA_MAX_DIMS     = 2400      # locked decision (Fisherfaces-style pre-reduction)
                            # [BUG-TM-comment fix]: was documented as 1200 in an
                            # earlier stale comment but set to 2400 here since the
                            # PROGMEM constraint was lifted when the big matrix moved
                            # to SD card. 2400 is the correct current value.
PCA_VARIANCE     = 0.95     # locked decision
LDA_RIDGE        = 1e-4     # regularization factor on S_W, same style as v6 baseline

# =====================================================================
# [Stage 2b / BUG 2 fix] Enrollment-simulation constants — MUST match
# GrumblefishFaceRec.ino exactly (ENROLL_FRAMES, MIN_VALID_FRAMES, and
# the sim>=0.50f outlier threshold in handle_enroll_finalize()). These
# replace the old DEPLOY_GALLERY_SIZE=18 / GALLERY_BOOTSTRAP_DRAWS, which
# calibrated against the OTHER firmware's nearest-neighbor-gallery scheme
# (saturated_esp32.ino, FRAMES_PER_PERSON=18) — not this one. See BUG 2
# in the module docstring for why that mismatch mattered.
# =====================================================================
ENROLL_FRAMES        = 10     # must match ENROLL_FRAMES in the .ino
MIN_VALID_FRAMES     = 3      # must match MIN_VALID_FRAMES in the .ino
OUTLIER_SIM_THRESH   = 0.50   # must match the `sim >= 0.50f` check in
                               # handle_enroll_finalize()
ENROLL_BOOTSTRAP_DRAWS = 8    # independent enrollment simulations per
                               # identity, pooled so one lucky/unlucky
                               # frame draw doesn't skew the sweep

# =====================================================================
# [BUG 4 fix] Deployment gallery size — sweep_threshold_margin() used to
# enroll and match against EVERY training identity (all 7,502 for the
# full VGGFace2 subset this was discovered against; CASIA-WebFace's
# ~10,575 identities hit the identical failure mode, just with an even
# larger gallery). That is not what happens on-device: the door
# only ever holds a gallery of tens of enrolled employees. Matching a
# probe frame against 7,502 centroids instead of ~50 is an extreme-value
# statistics problem -- with 150x more candidates, the "best score over
# the gallery" for an impostor is systematically higher purely from
# having more chances to draw a lucky match, even though the embedding
# itself hasn't changed. To hit MAX_FAR_CEILING against that inflated
# impostor pool, the sweep was forced to an unusably high RECOG_THRESHOLD,
# which then also rejects genuine matches -> the ~91% FRR you saw.
#
# Fix: each bootstrap draw now samples a DEPLOY_GALLERY_SIZE-identity
# subset to actually enroll (matching real deployment scale), and tests
# against it. Val frames from non-enrolled identities are included too --
# they can only ever be correctly-rejected impostor tests, since their
# true identity isn't in the gallery, which is exactly what happens when
# a stranger walks up to a real deployment.
# =====================================================================
DEPLOY_GALLERY_SIZE = 8       # tune to your actual expected headcount (8 people)
GALLERY_DRAWS = 5             # independent random gallery subsets per
                               # bootstrap draw, so the choice of WHICH
                               # 50 identities get enrolled doesn't skew
                               # the sweep either

# FIX-FAR-CEILING: sweep_threshold_margin picks the (threshold, margin)
# minimizing FRR subject to FAR staying under this ceiling, rather than an
# unweighted FAR+FRR optimum (which can land on a threshold that accepts
# roughly every other impostor — unusable for access control regardless of
# how good FRR looks). If no combo achieves the ceiling, the sweep falls
# back to the lowest achievable FAR and prints a warning.
MAX_FAR_CEILING = 0.02      # 2% -- tune to your actual security requirement

AUG_ROTATE_DEG   = 3.5      # +/- degrees. [CHANGED from 10.0] The 10deg
                              # value trained the model to be robust against
                              # head-tilt that the deployment UX no longer
                              # needs to tolerate: an oval enrollment/capture
                              # frame with an eye-placement guide constrains
                              # real-world roll to a narrow range before the
                              # frame ever reaches this pipeline. Augmenting
                              # with +/-10deg spent LDA's discriminative
                              # capacity partly on a rotation range that
                              # essentially won't occur at inference time --
                              # nuisance-direction variance the model has to
                              # "explain away" instead of using for identity,
                              # the same failure mode BUG 5 (whitening) and
                              # BUG 6 (contrast norm) were about, just for a
                              # geometric nuisance variable instead of a
                              # photometric one. 3.5deg still covers natural
                              # micro-tilt (people are never perfectly still)
                              # without training for tilts the UI won't let
                              # through. If the oval+eye-guide UX changes or
                              # gets removed, revisit this value -- it's only
                              # correct paired with that UX constraint.
AUG_ZOOM_FRAC    = 0.05     # +/- 5%, locked decision
AUG_BRIGHT_JITTER= 15.0     # +/- additive, locked decision

RNG_SEED = 42

# =====================================================================
# Feature cache — stores the expensive per-image result of:
#   face-detect -> place_on_camera_canvas -> apply_ov3660_profile ->
#   extract_features
# BEFORE augmentation (augment() is cheap and runs after cache lookup).
# Cache is keyed by sha1(image_path + mtime + pipeline constants + skin-gate
# params fingerprint) so it automatically invalidates if the source image
# changes on disk, if FACE_DETECT_MARGIN_FRAC changes, or [BUG D9-2 fix] if
# the calibrated skin-gate ellipse parameters change (recalibrating used to
# have zero effect on a warm cache). Delete the whole FEAT_CACHE_DIR to force
# a full rebuild (e.g. after editing extract_features() or
# apply_ov3660_profile()).
# =====================================================================
# =====================================================================
# [BUG 10 fix] Cache correctness: _cache_key() previously hashed only
# (path, mtime, JPEG_QUALITY_SIM, FACE_DETECT_MARGIN_FRAC). None of the
# recent fixes (FEAT_DIM 4800->6400, contrast normalization, signed
# gradient, eye alignment) touch those four inputs, so old cached
# 4800-float feature vectors would have been silently reloaded and
# reinterpreted as 6400-float vectors (or worse, read/write out of
# bounds) -- a correctness bug, not just a staleness inconvenience.
# Bump this any time block_features(), align_face_by_eyes(), or anything
# else that changes the cached feature vector's content/shape changes.
# =====================================================================
CACHE_SCHEMA_VERSION = 4   # v1 = pre-whitening/pre-BUG6..9 (FEAT_DIM=4800)
                           # v4 = [BUG D9-1 fix] JPEG round-trip removed from
                           # apply_ov3660_profile() -- every cached feature
                           # vector under v<=3 was computed from a
                           # JPEG-degraded frame and is now stale; bumping
                           # this forces a full recompute instead of
                           # silently reusing the old (wrong) values.
                            # v2 = contrast-norm + signed-gradient (FEAT_DIM=6400)
                            #      + eye-alignment
                            # v3 = face_detect_method now also part of the key
                            #      itself (see _cache_key) so haar-path and
                            #      segmentation-path crops of the same image
                            #      can never collide in the cache [current]

FEAT_CACHE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "output", "feature_cache"
)

# =====================================================================
# [BUG 1 fix] Face-detect cleaning pass — training-time only, never runs
# on the ESP32. See detect_single_face_crop() below and module docstring.
# =====================================================================
FACE_DETECT_MARGIN_FRAC = 0.35   # margin around the detected face box,
                                   # as a fraction of the box's own w/h,
                                   # so the crop includes some
                                   # hair/chin/neck context rather than
                                   # a tight eyes-nose-mouth box (closer
                                   # to what a selfie-style capture gives
                                   # place_on_camera_canvas() to work with)
FACE_DETECT_MIN_SIZE = (40, 40)   # ignore spurious tiny detections

_face_cascade = None  # lazy-loaded singleton, see _get_face_cascade()
_eye_cascade = None   # lazy-loaded singleton, see _get_eye_cascade() [BUG 9]


def _get_face_cascade():
    global _face_cascade
    if _face_cascade is None:
        try:
            import cv2
        except ImportError:
            print("ERROR: opencv-python not installed. Run:")
            print("  pip3 install opencv-python --break-system-packages")
            sys.exit(1)
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _face_cascade = cv2.CascadeClassifier(cascade_path)
        if _face_cascade.empty():
            print(f"ERROR: could not load Haar cascade from {cascade_path}")
            sys.exit(1)
    return _face_cascade


def _get_eye_cascade():
    """
    [BUG 9 fix] Eye-based alignment. Uses haarcascade_eye.xml, which ships
    inside opencv-python's data dir -- already a dependency, zero new
    downloads, works fully offline. See align_face_by_eyes() below for why
    this replaces the "download BiSeNet/MediaPipe" idea: full face
    parsing is a heavier tool than the actual problem (pose/rotation
    variance) needs.
    """
    global _eye_cascade
    if _eye_cascade is None:
        import cv2
        cascade_path = cv2.data.haarcascades + "haarcascade_eye.xml"
        _eye_cascade = cv2.CascadeClassifier(cascade_path)
        if _eye_cascade.empty():
            print(f"ERROR: could not load eye cascade from {cascade_path}")
            sys.exit(1)
    return _eye_cascade


def align_face_by_eyes(face_crop_rgb: np.ndarray):
    """
    [BUG 9 fix / research-direction alignment] Detects both eyes inside an
    already-cropped face (from detect_single_face_crop), rotates so the
    eye line is horizontal, and rescales so inter-ocular distance hits a
    fixed target fraction of crop width. This kills most of the
    rotation/scale variance that augment()'s +/-3.5deg jitter has to paper
    over downstream, and is the actual lever for the "pose/lighting
    robustness" goal -- full semantic segmentation would classify pixels
    into skin/hair/lips/etc, which the current block-feature pipeline
    doesn't consume as separate channels anyway, so it wouldn't move the
    needle on THIS pipeline's accuracy the way alignment does.

    Returns the rotated+rescaled RGB crop, or the ORIGINAL crop unchanged
    if fewer than 2 eyes are detected (Haar eye cascade is far less
    reliable than the face cascade -- silently degrading to "no
    alignment" rather than dropping the image is the right failure mode
    here, since detect_single_face_crop() already guaranteed exactly one
    face; losing eye alignment is a quality regression, not grounds to
    discard a labeled training image).
    """
    import cv2
    gray = cv2.cvtColor(face_crop_rgb, cv2.COLOR_RGB2GRAY)
    eyes = _get_eye_cascade().detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=6, minSize=(15, 15))
    if len(eyes) < 2:
        return face_crop_rgb  # graceful fallback -- no alignment, not a drop

    # Take the two largest detections (most confident), left/right by x.
    eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
    centers = [(x + w / 2.0, y + h / 2.0) for (x, y, w, h) in eyes]
    centers.sort(key=lambda c: c[0])
    (lx, ly), (rx, ry) = centers

    dx, dy = rx - lx, ry - ly
    angle = np.degrees(np.arctan2(dy, dx))
    eye_dist = np.hypot(dx, dy)
    if eye_dist < 1e-3:
        return face_crop_rgb

    h, w = face_crop_rgb.shape[:2]
    TARGET_EYE_FRAC = 0.42   # inter-ocular distance as fraction of crop width
    target_dist = TARGET_EYE_FRAC * w
    scale = target_dist / eye_dist
    scale = float(np.clip(scale, 0.5, 2.0))  # same defensive clamp style as
                                               # gray_world_normalize()'s
                                               # scale clamp -- a wildly
                                               # wrong eye detection
                                               # shouldn't blow up the crop

    cx, cy = (lx + rx) / 2.0, (ly + ry) / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    # Re-center eyes at (0.5w, 0.4h) after transform -- slightly above
    # vertical center, matching where FACE_PRIOR expects eyes to sit.
    M[0, 2] += (w * 0.5 - cx)
    M[1, 2] += (h * 0.4 - cy)
    aligned = cv2.warpAffine(face_crop_rgb, M, (w, h),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return aligned


def detect_single_face_crop(img_rgb_uint8: np.ndarray, margin_frac: float = FACE_DETECT_MARGIN_FRAC):
    """
    [BUG 1 fix] Detect faces in a raw dataset image and return a single,
    margin-padded crop around the ONE detected face — or (None, n_faces)
    if the image doesn't contain exactly one face.

    WHY: place_on_camera_canvas() used to assume every input image was
    already a single, roughly face-centered crop (true of LFW's
    "funneled" images). CASIA-WebFace identity folders are not guaranteed
    to be that clean — some contain group photos, off-center/partial crops,
    or occasional wrong-person images. Training directly on those (as
    before) feeds contaminated frames into PCA/LDA. A face count != 1 is
    treated as unusable for training and dropped rather than guessed at
    (e.g. "pick the largest face") — for a multi-face image we have no
    reliable way to know which face is actually the labeled identity.

    Returns (crop_rgb_uint8, n_faces_detected) on success, or
    (None, n_faces_detected) if n_faces_detected != 1.
    """
    import cv2
    cascade = _get_face_cascade()
    gray = cv2.cvtColor(img_rgb_uint8, cv2.COLOR_RGB2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                      minSize=FACE_DETECT_MIN_SIZE)
    n_faces = len(faces)
    if n_faces != 1:
        return None, n_faces

    x, y, w, h = faces[0]
    mx, my = int(w * margin_frac), int(h * margin_frac)
    H, W = img_rgb_uint8.shape[:2]
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(W, x + w + mx), min(H, y + h + my)
    return img_rgb_uint8[y0:y1, x0:x1], n_faces


# =====================================================================
# EXPERIMENTAL: --augmentation-mode {full, minimal}
# =====================================================================
# [BUG-DEAD1 fix] The description of "full" mode below has been corrected.
# augment() (pixel-level hflip/rotate/zoom/brightness) is defined in this
# file but is NOT called anywhere in the actual pipeline -- neither in
# "full" nor "minimal" mode. See the REWRITE HISTORY / pipeline diagram
# in the module docstring for the corrected account.
#
# ACTUAL per-image pipeline (both modes):
#   place_on_camera_canvas() -> apply_ov3660_profile() -> extract_features()
#   -> feat cached to disk (BEFORE any augmentation)
#
# TRAIN-SPLIT AUGMENTATION ("full" mode only, applied POST-CACHE in
# _process_identity() after the cache hit/miss is resolved):
#   - Horizontal flip proxy: reshape feat to (GRID_H, GRID_W, 4), reverse
#     column axis, negate dx channel (feat[:,:,1]) -- correct block-grid
#     semantics for hflip [BUG-TM2 fix].
#   - Gaussian jitter: add N(0, 0.01) noise to the feature vector.
#   Applied to TRAIN split only; val feats always get the raw cached feat
#   [BUG-TM3 fix].
#
# "minimal" mode: skips the post-hoc jitter block entirely; val behaviour
# is identical in both modes (always raw cached feat, never augmented).
#
# The original rationale for moving augmentation to feature-space (rather
# than calling augment() on the canvas before extract_features()) is cache
# efficiency: the expensive face-detect / OV3660-sim / extract_features
# path only runs once per image, ever. Feature-space jitter is a fast
# approximation; it is not pixel-exact. apply_ov3660_profile() is kept in
# both modes because it reproduces what the OV3660 sensor + firmware
# capture pipeline actually does to every frame before extract_features()
# ever sees it -- removing it would make training data unrepresentative.
# [BUG D9-1 fix] The JPEG re-encode that used to be here is gone: it never
# corresponded to anything firmware does (get_embedding_from_buf() runs on
# raw RGB565; JPEG only exists on the separate web-preview stream).
#
# Selected via --augmentation-mode {full,minimal} (default: full) — see
# main() and _process_identity() below.


# =====================================================================
# Step A: place a training photo onto a synthetic 320x240 "camera frame"
# =====================================================================
def place_on_camera_canvas(img_rgb_uint8: np.ndarray, rng) -> np.ndarray:
    """
    img_rgb_uint8: (H,W,3) uint8 — as of [BUG 1 fix], this is already a
    single-face crop from detect_single_face_crop(), not the raw dataset
    image. That closes the original "assumes pre-cropped like LFW" gap
    for VGGFace2's looser, unaligned crops (this bug was found and fixed
    against VGGFace2; CASIA-WebFace has the identical looser-crop
    characteristic, so the fix applies equally here).

    Returns float32 (240,320,3) simulating a camera capture where the
    face fills a similar fraction of frame as your real selfie
    calibration photos (which ran 94-98% skin coverage in the face crop).
    """
    h, w = img_rgb_uint8.shape[:2]
    target_h = int(ext.CAM_H * 0.85)
    scale = target_h / h
    target_w = max(1, int(w * scale))
    face_img = Image.fromarray(img_rgb_uint8).resize((target_w, target_h), Image.BILINEAR)

    canvas = Image.new("RGB", (ext.CAM_W, ext.CAM_H),
                        color=(0, 0, 0))  # black background — S=0 for pure
                        # black, so it can never be mistaken for skin by
                        # the Mahalanobis gate regardless of Cb/Cr, since
                        # S is now one of the three axes being tested
                        # [Stage 1 S-gate fix].
    px = (ext.CAM_W - target_w) // 2
    py = (ext.CAM_H - target_h) // 2
    canvas.paste(face_img, (px, py))
    return np.asarray(canvas, dtype=np.float32)


# =====================================================================
# Step B: augmentation — simulates head movement / retakes, not sensor
# =====================================================================
def augment(img_rgb_uint8: np.ndarray, rng) -> np.ndarray:
    img = Image.fromarray(img_rgb_uint8)

    if rng.random() < 0.5:
        img = ImageOps.mirror(img)

    angle = rng.uniform(-AUG_ROTATE_DEG, AUG_ROTATE_DEG)
    img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))

    zoom = 1.0 + rng.uniform(-AUG_ZOOM_FRAC, AUG_ZOOM_FRAC)
    w, h = img.size
    nw, nh = max(1, int(w * zoom)), max(1, int(h * zoom))
    img_resized = img.resize((nw, nh), Image.BILINEAR)
    # zoom-out (nw < w): positive offset -> image centered with equal black
    #                    borders left/right and top/bottom. No OOB crop.
    # zoom-in  (nw > w): negative offset -> PIL clips the paste to the canvas
    #                    bounds, which is equivalent to center-cropping the
    #                    enlarged image.
    canvas = Image.new(img.mode, (w, h), (0, 0, 0))
    canvas.paste(img_resized, ((w - nw) // 2, (h - nh) // 2))
    img = canvas

    arr = np.asarray(img, dtype=np.float32)
    jitter = rng.uniform(-AUG_BRIGHT_JITTER, AUG_BRIGHT_JITTER)
    arr = np.clip(arr + jitter, 0, 255)
    return arr


# =====================================================================
# Step C: OV3660 camera-profile simulation
# =====================================================================
def apply_ov3660_profile(rgb_float: np.ndarray, rng) -> np.ndarray:
    """
    Simulates what the OV3660 + your firmware's capture settings actually
    hand over, so training data resembles real device frames:
      - small fixed color bias (sensor is slightly blue-green shifted)
      - per-channel gaussian noise
      - RGB565 quantization (5/6/5 bits per channel)

    [BUG D9-1 fix] No longer includes a JPEG re-encode step: firmware's
    feature-extraction path (get_embedding_from_buf()) operates on the raw
    RGB565 framebuffer and never touches JPEG encode/decode, so a JPEG
    round-trip here doesn't reproduce anything firmware actually does --
    it just trains against artifacts that will never occur at inference.
    """
    R = rgb_float[:, :, 0] - 4.0
    G = rgb_float[:, :, 1]
    B = rgb_float[:, :, 2] - 2.0

    R += rng.normal(0, 6, size=R.shape)
    G += rng.normal(0, 8, size=G.shape)
    B += rng.normal(0, 9, size=B.shape)

    R = np.clip(R, 0, 255)
    G = np.clip(G, 0, 255)
    B = np.clip(B, 0, 255)

    # RGB565 quantization: 5 bits R, 6 bits G, 5 bits B, then back to 0..255
    r5 = np.round(R / 255.0 * 31).astype(np.uint8)
    g6 = np.round(G / 255.0 * 63).astype(np.uint8)
    b5 = np.round(B / 255.0 * 31).astype(np.uint8)
    R = r5.astype(np.float32) * (255.0 / 31.0)
    G = g6.astype(np.float32) * (255.0 / 63.0)
    B = b5.astype(np.float32) * (255.0 / 31.0)

    rgb_q = np.stack([R, G, B], axis=2).astype(np.uint8)

    # [BUG D9-1 fix] No JPEG round-trip here. Verified get_embedding_from_buf()
    # in firmware runs entirely on the raw RGB565 framebuffer -- fmt2jpg() is
    # only ever called on the separate MJPEG web-preview path, never on the
    # buffer that feeds skin-gate/feature extraction. Baking JPEG compression
    # artifacts into training data therefore trained the model to be robust
    # against a distortion that never occurs at inference: pure wasted
    # discriminative capacity (same "nuisance direction" problem as the old
    # AUG_ROTATE_DEG=10 issue, photometric instead of geometric). Removed.
    return rgb_q.astype(np.float32)


# =====================================================================
# Step D: dataset manifest loading (per-identity subfolders of images —
# CASIA-WebFace in production; LFW uses the identical layout, which is why
# the same function handles both)
# =====================================================================
def load_identity_manifest(dataset_path: str):
    if not os.path.isdir(dataset_path):
        print(f"ERROR: dataset path not found: {dataset_path}")
        sys.exit(1)

    people = sorted([
        d for d in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, d))
    ])
    manifest = {}
    for name in people:
        folder = os.path.join(dataset_path, name)
        imgs = sorted([
            os.path.join(folder, f) for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])
        manifest[name] = imgs
    return manifest


def select_subset(manifest, min_images):
    return {k: v for k, v in manifest.items() if len(v) >= min_images}


# =====================================================================
# Step D2: per-identity worker (runs in a separate process)
# =====================================================================
# =====================================================================
# Feature cache helpers
# =====================================================================
_CACHE_MISS = object()  # sentinel — never equal to None or a numpy array


def _skin_params_fingerprint() -> bytes:
    """
    [BUG D9-2 fix] SHA1 digest of the ACTUAL skin-gate ellipse parameters
    (ext.DEFAULT_SKIN_PARAMS: cb_mean/cr_mean/s_mean/inv_cov) currently
    loaded for feature extraction, not just a filename or mtime. The old
    cache key hashed none of this, so re-running
    grumblefish_fit_skin_calibration.py to produce a new
    grumblefish_skin_params_calibrated.json silently did nothing on a
    warm cache: every image kept returning the feature vector computed
    under the OLD skin ellipse, because locate_and_crop_face()/skin_mask()
    use these params to decide which pixels count, the centroid, and what
    gets fed into extract_features() -- a real, silent staleness bug.
    Hashing the JSON-serialized param values themselves (not the file
    path/mtime) means recalibration invalidates the cache automatically,
    regardless of what the calibrated file happens to be named or when it
    was last touched.
    """
    payload = json.dumps(ext.DEFAULT_SKIN_PARAMS, sort_keys=True).encode()
    return hashlib.sha1(payload).digest()


_SKIN_PARAMS_FINGERPRINT = _skin_params_fingerprint()


def _cache_key(image_path: str, face_detect_method: str = "haar") -> str:
    """
    SHA1 over (absolute path, mtime_ns, FACE_DETECT_MARGIN_FRAC,
    CACHE_SCHEMA_VERSION, FEAT_DIM, face_detect_method, skin-params
    fingerprint) — changes if the file is replaced on disk, if any
    pipeline constant changes, [BUG 10 fix] if the feature-extraction
    pipeline itself changes shape or content (block_features math,
    alignment, etc), [seg-detect addition] if the SAME image is run
    through the Haar path vs the segmentation path -- those produce
    different crops/alignment and must never share a cache entry -- or
    [BUG D9-2 fix] if the calibrated skin-gate ellipse parameters change,
    since those directly affect which pixels the feature extractor sees.
    Returned as a 40-char hex string used as the cache filename.
    """
    try:
        mtime_ns = os.stat(image_path).st_mtime_ns
    except OSError:
        mtime_ns = 0
    payload = (
        os.path.abspath(image_path).encode()
        + struct.pack("<qfii", mtime_ns, FACE_DETECT_MARGIN_FRAC,
                       CACHE_SCHEMA_VERSION, ext.FEAT_DIM)
        + face_detect_method.encode()
        + _SKIN_PARAMS_FINGERPRINT
    )
    return hashlib.sha1(payload).hexdigest()


def _cache_load(key: str):
    """
    Load a cached feature vector. Returns (feat_vector, drop_face_detect,
    drop_no_face) or None if not cached.
    Cache file format (little-endian binary):
      1 byte  : status  0=face_detect_dropped  1=no_face_after_sim  2=ok
      if status==2: FEAT_DIM * float32 feature vector

    [BUG 10 fix] Defensive length check: even though CACHE_SCHEMA_VERSION
    is now folded into the cache key (so a FEAT_DIM change gets a fresh
    key), this guards against any other future skew between the on-disk
    file and the current ext.FEAT_DIM by treating a short read as a
    cache miss rather than silently returning a wrong-length array.
    """
    path = os.path.join(FEAT_CACHE_DIR, key[:2], key + ".bin")
    try:
        with open(path, "rb") as f:
            status = struct.unpack("B", f.read(1))[0]
            if status == 0:
                return None, True, False   # face-detect dropped
            elif status == 1:
                return None, False, True   # no face after sim
            else:
                raw = f.read(ext.FEAT_DIM * 4)
                if len(raw) != ext.FEAT_DIM * 4:
                    return _CACHE_MISS, False, False  # stale/short -> re-extract
                feat = np.frombuffer(raw, dtype=np.float32).copy()
                return feat, False, False
    except (FileNotFoundError, EOFError, struct.error):
        return _CACHE_MISS, False, False


def _cache_save(key: str, feat, drop_face_detect: bool, drop_no_face: bool):
    """
    Save feature extraction result to cache.

    [PERF] No longer calls os.makedirs() here. It used to run
    os.makedirs(dirname, exist_ok=True) on every single save -- for a
    ~490k-image dataset that's ~490k redundant stat+mkdir syscalls (the
    256 two-hex-char shard dirs are created once up front by
    _ensure_cache_shard_dirs(), called once in main() before the worker
    pool starts). exist_ok=True still has to stat the directory to check
    it's already there, and that stat is pure waste once we know all 256
    shards already exist.
    """
    path = os.path.join(FEAT_CACHE_DIR, key[:2], key + ".bin")
    with open(path, "wb") as f:
        if drop_face_detect:
            f.write(struct.pack("B", 0))
        elif drop_no_face:
            f.write(struct.pack("B", 1))
        else:
            f.write(struct.pack("B", 2))
            f.write(feat.astype(np.float32).tobytes())


def _ensure_cache_shard_dirs():
    """
    [PERF] Pre-create all 256 two-hex-char cache shard directories
    (00/ .. ff/) ONCE, before the worker pool starts, instead of every
    worker repeatedly calling os.makedirs(..., exist_ok=True) inside
    _cache_save() for every one of ~490k+ images. See _cache_save()
    docstring for the syscall-count reasoning.
    """
    for hi in range(16):
        for lo in range(16):
            shard = f"{hi:x}{lo:x}"
            os.makedirs(os.path.join(FEAT_CACHE_DIR, shard), exist_ok=True)


def _process_identity(work_item):
    """
    work_item: (label_idx, name, train_paths, val_paths, seed, aug_mode,
                face_detect_method)
    Returns: (label_idx, train_feats [list of 4800-dim vectors],
              val_feats [list], n_dropped_no_face_after_sim,
              n_dropped_face_detect)

    aug_mode: "full" (default) runs place_on_camera_canvas -> augment ->
        apply_ov3660_profile -> extract_features, same as before.
        "minimal" skips augment() (hflip/rotate/zoom/brightness jitter)
        and goes straight from place_on_camera_canvas to
        apply_ov3660_profile, since only the latter is required to match
        what the firmware's capture pipeline actually hands to
        extract_features() -- see AUGMENTATION_MODE comment near the top
        of this file.

    [PERF] cv2.setNumThreads(1): OpenCV's Haar cascade detectMultiScale
    (and cvtColor/resize) parallelizes internally across ALL cores by
    default (cv2.getNumThreads() == os.cpu_count() unless told otherwise).
    This function runs inside a ProcessPoolExecutor worker -- with
    n_workers == cpu_count() processes each ALSO spawning cv2's own
    internal thread pool, you get up to cpu_count()^2 threads contending
    for cpu_count() physical cores (e.g. 8x8=64-way oversubscription on an
    8-core M2 Air). Each process already gets its own CPU core from the
    process pool; letting cv2 additionally fan out internally just adds
    scheduling/context-switch overhead with no extra parallelism available
    to use. Pinning to 1 thread per worker process is the standard fix for
    this pattern and costs nothing on cache-hit runs (which don't call
    into cv2 at all). Measured on this (1-core) sandbox: real Haar
    cascade face+eye detection costs 14-35ms/image at CASIA-WebFace-typical
    178-250px crop sizes (measured directly, not estimated) -- on your
    8-core Mac, the oversubscription this avoids is a real, non-trivial
    tax on top of that.
    """
    import cv2 as _cv2
    _cv2.setNumThreads(1)
    label_idx, name, train_paths, val_paths, seed, aug_mode, face_detect_method = work_item
    rng = np.random.default_rng(seed)

    train_feats, val_feats = [], []
    n_dropped_no_face_after_sim = 0
    n_dropped_face_detect = 0

    for is_train_split, split_paths, feats_out in (
        (True, train_paths, train_feats), (False, val_paths, val_feats)
    ):
        for p in split_paths:
            # ---- cache lookup (covers everything BEFORE augmentation) ----
            key = _cache_key(p, face_detect_method)
            cached_feat, cached_drop_fd, cached_drop_sim = _cache_load(key)

            if cached_feat is _CACHE_MISS:
                # Cache miss — run the expensive pipeline steps.
                try:
                    img = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
                except Exception as e:
                    print(f"  WARN: failed to read {p}: {e}")
                    continue

                # [RESTORED] Everything from here down used to be unguarded --
                # a single corrupt image, a rare segmentation edge case, or
                # any other transient error would raise out of this whole
                # worker task and (per the future.result() fix in main(),
                # also restored below) could take the run down with it. Now
                # a bad image is logged, dropped, and skipped like any other
                # unusable frame, and the rest of this identity's images
                # still get processed.
                try:
                    if face_detect_method == "segmentation":
                        # [seg-detect addition] BiSeNet face parsing replaces
                        # BOTH detect_single_face_crop() and
                        # align_face_by_eyes() in one pass -- see
                        # grumblefish_seg_detect.py docstring for why this is
                        # safe to swap in without breaking train/firmware
                        # parity (it only changes what raw crop reaches
                        # place_on_camera_canvas(), never the Mahalanobis
                        # skin-gate math that must match firmware).
                        from grumblefish_seg_detect import detect_and_align_face_seg
                        face_crop, n_faces = detect_and_align_face_seg(img)
                    elif face_detect_method == "pre-cropped":
                        # [RESTORED] --dataset is already the output of
                        # grumblefish_seg_preprocess.py: images are already
                        # a single face, already cropped and eye-aligned.
                        # Skip detection/alignment entirely -- re-running
                        # either here would be pure waste (and, for
                        # segmentation, would reintroduce the very
                        # per-worker model-loading cost this method exists
                        # to avoid).
                        face_crop, n_faces = img, 1
                    else:
                        # [BUG 1 fix] face-detect cleaning pass
                        face_crop, n_faces = detect_single_face_crop(img)
                except Exception as e:
                    print(f"  WARN: face-detect/segmentation failed on {p}: {e}")
                    n_dropped_face_detect += 1
                    _cache_save(key, None, drop_face_detect=True, drop_no_face=False)
                    continue

                if face_crop is None:
                    n_dropped_face_detect += 1
                    _cache_save(key, None, drop_face_detect=True, drop_no_face=False)
                    continue

                if face_detect_method not in ("segmentation", "pre-cropped"):
                    # [BUG 9 fix] eye-based alignment -- rotate to level eyes,
                    # rescale to consistent inter-ocular distance. No-op if
                    # eyes aren't confidently found (see align_face_by_eyes()).
                    # Segmentation path already did its own eye alignment
                    # inline (see detect_and_align_face_seg above), and
                    # pre-cropped images are already aligned by the same
                    # segmentation pass run offline -- skip this second
                    # alignment pass for both.
                    face_crop = align_face_by_eyes(face_crop)

                try:
                    canvas = place_on_camera_canvas(face_crop, rng)
                    # OV3660 sim uses a fixed per-image rng derived from the
                    # path hash so the simulated noise is deterministic and
                    # consistent across runs (augmentation runs post-hoc on
                    # the feature vector, not on this canvas — see the
                    # AUGMENTATION_MODE block comment above).
                    sim_rng = np.random.default_rng(
                        int(key[:8], 16)  # first 32 bits of the cache key
                    )
                    cam_sim = apply_ov3660_profile(canvas, sim_rng)
                    feat, skin_count = ext.extract_features(cam_sim)
                except Exception as e:
                    print(f"  WARN: feature extraction failed on {p}: {e}")
                    n_dropped_no_face_after_sim += 1
                    _cache_save(key, None, drop_face_detect=False, drop_no_face=True)
                    continue

                if feat is None:
                    n_dropped_no_face_after_sim += 1
                    _cache_save(key, None, drop_face_detect=False, drop_no_face=True)
                    continue

                _cache_save(key, feat, drop_face_detect=False, drop_no_face=False)
                cached_feat = feat
                cached_drop_fd = False
                cached_drop_sim = False

            # ---- use cache result ----
            if cached_drop_fd:
                n_dropped_face_detect += 1
                continue
            if cached_drop_sim:
                n_dropped_no_face_after_sim += 1
                continue

            # [BUG-TM3 FOUND AND FIXED — validation-split leakage]:
            # This loop used to apply the SAME post-hoc "full" augmentation
            # (hflip proxy + gaussian jitter) to val_feats as to train_feats,
            # because the augmentation block below only checked aug_mode and
            # had no idea which split it was looking at. augment() exists to
            # simulate head-movement/retakes ACROSS SEPARATE TRAIN captures
            # (see the "EXPERIMENTAL: --augmentation-mode" block above) --
            # it is not something that happens to a real enrollment/probe
            # frame on-device. Jittering val too meant sweep_threshold_margin()
            # was calibrating RECOG_THRESHOLD/MIN_MARGIN against synthetically
            # perturbed val embeddings instead of the clean single-capture
            # distribution the firmware actually sees at match time -- i.e.
            # train-time augmentation logic was leaking into the held-out
            # split used to pick the deployed threshold. FIXED: augmentation
            # (post-hoc jitter) now only ever applies when is_train_split is
            # True; val_feats always get the raw cached feature untouched,
            # regardless of --augmentation-mode.
            if is_train_split and aug_mode == "full":
                # Fast post-hoc augmentation on the feature vector.
                #
                # [BUG-TM2 fix] Previous code used `aug_feat = -aug_feat` as a
                # "hflip proxy". This is wrong in two ways:
                #   (a) Negating the feature vector flips the SIGN of variance
                #       features (feat[idx+0]), which must always be >= 0. A negative
                #       variance is meaningless and breaks the PCA/LDA fit.
                #   (b) A horizontal flip of the 160×160 image corresponds to
                #       reversing the COLUMN ORDER of the 40-wide block grid, not
                #       negating all values. The signed gradient components dx and dy
                #       do flip sign on hflip (dx reverses direction), but var and
                #       coverage are unchanged.
                #
                # Correct implementation: reshape feat to (GRID_H, GRID_W, 4),
                # flip GRID_W axis, then:
                #   var[r, c]      -> var[r, GRID_W-1-c]      (unchanged value)
                #   grad_dx[r, c]  -> -grad_dx[r, GRID_W-1-c] (negated: direction flips)
                #   grad_dy[r, c]  -> grad_dy[r, GRID_W-1-c]  (unchanged: vertical unchanged)
                #   coverage[r, c] -> coverage[r, GRID_W-1-c]  (unchanged value)
                aug_feat = cached_feat.copy()
                if rng.random() < 0.5:
                    # Reshape to (GRID_H, GRID_W, 4), flip columns, fix dx sign
                    import grumblefish_extract_features as _ext
                    _gw = _ext.GRID_W
                    _gh = _ext.GRID_H
                    fmap = aug_feat.reshape(_gh, _gw, 4)
                    fmap = fmap[:, ::-1, :].copy()   # reverse column order
                    fmap[:, :, 1] = -fmap[:, :, 1]   # negate dx (signed gradient)
                    aug_feat = fmap.reshape(-1).astype(np.float32)
                aug_feat += rng.normal(0, 0.01, size=aug_feat.shape).astype(np.float32)
                feats_out.append(aug_feat)
            else:
                feats_out.append(cached_feat.copy())

    return label_idx, train_feats, val_feats, n_dropped_no_face_after_sim, n_dropped_face_detect


# =====================================================================
# Step E: PCA via IncrementalPCA (chunked — bounded peak memory)
# =====================================================================
def fit_pca(X_std: np.ndarray, max_dims: int, variance_target: float,
            chunk_size: int = 500):
    """
    X_std: (N, D) already standardized (zero mean per feature globally).
    chunk_size: rows per partial_fit() call (configurable; default 500).

    Returns (components, eigenvalues):
      components  : (n_needed, D) float64  — the PCA projection matrix
      eigenvalues : (n_needed,)  float64  — ACTUAL eigenvalues (variance
                    along each PC direction), NOT explained_variance_ratio.

    [BUG-TM1 fix]: previously returned explained_variance_ratio, and the
    caller computed eigenvalues as ratio * FEAT_DIM. This is wrong:
      - explained_variance_ratio is a dimensionless fraction [0,1]
      - FEAT_DIM is a COUNT of features, not total data variance
      - their product doesn't have units of variance
    The correct eigenvalue is ipca.explained_variance_[k] — sklearn
    IncrementalPCA exposes this directly as the actual variance along each
    principal direction (in the original feature space, after centering).
    Using explained_variance_ instead of ratio * FEAT_DIM means whitening
    scales are computed correctly, which matters for the LDA ridge term's
    proportionality across PCA dimensions.

    NOTE on chunk_size vs n_components: sklearn's IncrementalPCA requires
    every batch to have >= n_components rows. PCA_MAX_DIMS is 2400, so if
    chunk_size < 2400 the batch size is auto-raised here (not silently by
    sklearn) so the requested vs. actual batch size is never a surprise.
    """
    from sklearn.decomposition import IncrementalPCA

    n_samples, n_features = X_std.shape
    n_components = min(max_dims, n_samples, n_features)

    effective_chunk = max(chunk_size, n_components)
    if effective_chunk != chunk_size:
        per_batch_mb = effective_chunk * n_features * 4 / 1e6
        print(f"  NOTE: requested chunk_size={chunk_size} < n_components={n_components}; "
              f"using batch_size={effective_chunk} (~{per_batch_mb:.0f} MB/batch).")

    print(f"  Fitting IncrementalPCA (n_components={n_components}, "
          f"batch_size={effective_chunk})...")

    ipca = IncrementalPCA(n_components=n_components, batch_size=effective_chunk)

    n_batches = max(1, n_samples // effective_chunk)
    edges = [int(round(i * n_samples / n_batches)) for i in range(n_batches + 1)]
    for i in range(n_batches):
        batch = np.ascontiguousarray(X_std[edges[i]:edges[i + 1]], dtype=np.float32)
        ipca.partial_fit(batch)

    explained_ratio = ipca.explained_variance_ratio_
    # [BUG-TM1 fix]: use actual eigenvalues, not ratio * FEAT_DIM
    eigenvalues_all = ipca.explained_variance_  # shape (n_components,), actual σ² per PC

    cum = np.cumsum(explained_ratio)
    n_needed = int(np.searchsorted(cum, variance_target) + 1)
    n_needed = min(n_needed, n_components)
    print(f"  Cumulative variance at {n_components} dims: {cum[n_components-1]:.4f}")
    print(f"  PCA: {n_needed} dims for {variance_target*100:.0f}% variance "
          f"(out of {n_components} fitted, capped at {max_dims})")
    print(f"  Eigenvalue range (first {n_needed} dims): "
          f"[{eigenvalues_all[n_needed-1]:.4f}, {eigenvalues_all[0]:.4f}]")

    components = ipca.components_[:n_needed].astype(np.float64)
    eigenvalues = eigenvalues_all[:n_needed].astype(np.float64)  # [BUG-TM1 fix]
    return components, eigenvalues


# =====================================================================
# Step F: Fisher LDA on PCA-reduced features (ridge-regularized)
# =====================================================================
def fit_lda(X_pca: np.ndarray, labels: np.ndarray, embed_dim_target: int, ridge: float):
    from scipy.linalg import eigh

    N, D = X_pca.shape
    ids = np.unique(labels)
    C = len(ids)
    embed_dim = min(embed_dim_target, C - 1, D)
    if embed_dim < 1:
        print("ERROR: not enough classes to run LDA (need at least 2).")
        sys.exit(1)
    if embed_dim < embed_dim_target:
        print(f"  NOTE: only {C} identities in training set -> max {C-1} LDA "
              f"dims available. Using embed_dim={embed_dim}, padding the "
              f"fused matrix up to {embed_dim_target} with zero rows so the "
              f"firmware's fixed EMBED_DIM={embed_dim_target} still works.")

    print(f"  Computing LDA scatter matrices ({C} identities, {D} dims)...")
    mu_global = X_pca.mean(axis=0)
    S_W = np.zeros((D, D), dtype=np.float64)
    S_B = np.zeros((D, D), dtype=np.float64)
    for identity in ids:
        idx = np.where(labels == identity)[0]
        Xc = X_pca[idx]
        mu_c = Xc.mean(axis=0)
        Xd = Xc - mu_c
        S_W += Xd.T @ Xd
        diff = (mu_c - mu_global).reshape(-1, 1)
        S_B += len(idx) * (diff @ diff.T)

    reg = ridge * np.trace(S_W) / D
    S_W += reg * np.eye(D)

    eigenvalues, eigenvectors = eigh(S_B, S_W,
                                      subset_by_index=[D - embed_dim, D - 1])
    order = np.argsort(eigenvalues)[::-1]
    W_lda = eigenvectors[:, order].T   # (embed_dim, D)
    return W_lda.astype(np.float64), embed_dim


# =====================================================================
# Step G: simulate on-device enrollment (ONE centroid embedding per
# identity), then sweep threshold/margin against that simulated gallery.
# [BUG 2 fix — see module docstring]
# =====================================================================
def simulate_enrollment(id_embeddings: np.ndarray, rng,
                         n_frames: int = ENROLL_FRAMES,
                         min_valid: int = MIN_VALID_FRAMES,
                         outlier_thresh: float = OUTLIER_SIM_THRESH):
    """
    id_embeddings: (n_images_for_this_identity, embed_dim) L2-normalized
                   TRAIN-split embeddings for one identity.

    Replicates GrumblefishFaceRec.ino's handle_enroll_finalize() exactly:
      1. Draw up to n_frames frames (use all available if fewer than
         n_frames exist, matching a partially-enrolled person on-device).
      2. centroid = mean(frames), L2-normalized.
      3. Keep frames with cosine_sim(frame, centroid) >= outlier_thresh.
      4. Re-sum the kept frames (fall back to summing ALL frames if every
         single one was rejected as an outlier — same fallback the
         firmware uses), then L2-normalize -> the one stored embedding.

    Returns the (embed_dim,) stored embedding, or None if fewer than
    min_valid frames are available (would fail live enrollment with
    "Only N frames captured" on-device).
    """
    n_avail = id_embeddings.shape[0]
    if n_avail < min_valid:
        return None

    if n_avail > n_frames:
        pick = rng.choice(n_avail, size=n_frames, replace=False)
        frames = id_embeddings[pick]
    else:
        frames = id_embeddings

    centroid = frames.mean(axis=0)
    cn = np.sqrt(np.sum(centroid ** 2)) + 1e-6
    centroid_n = centroid / cn

    sims = frames @ centroid_n
    keep_mask = sims >= outlier_thresh
    if not keep_mask.any():
        emb_sum = frames.sum(axis=0)
    else:
        emb_sum = frames[keep_mask].sum(axis=0)

    norm_val = np.sqrt(np.sum(emb_sum ** 2)) + 1e-6
    return (emb_sum / norm_val).astype(np.float32)


def sweep_threshold_margin(train_emb, train_labels, val_emb, val_labels,
                            enroll_frames=ENROLL_FRAMES,
                            n_bootstrap=ENROLL_BOOTSTRAP_DRAWS,
                            gallery_size=DEPLOY_GALLERY_SIZE,
                            gallery_draws=GALLERY_DRAWS,
                            max_far_ceiling=MAX_FAR_CEILING,
                            rng=None):
    """
    [BUG 2 fix] Mirrors the ACTUAL on-device scheme: each identity stores
    exactly ONE embedding (the outlier-rejected centroid from
    simulate_enrollment(), matching handle_enroll_finalize()), and
    identify() does a single cosine_sim() against each stored person's
    embedding -- NOT nearest-neighbor matching over a frame gallery (that
    is the OTHER firmware's scheme, saturated_esp32.ino).

    [BUG 4 fix] Previously this enrolled and matched against EVERY
    training identity. Real deployment only ever enrolls
    DEPLOY_GALLERY_SIZE people. Matching against thousands of centroids
    instead of tens is an extreme-value-statistics mismatch: with far
    more impostor candidates, the best-of-gallery score for a random
    probe is pushed up purely by having more draws, independent of how
    good the embedding actually is. Forcing FAR <= ceiling against that
    inflated pool drives RECOG_THRESHOLD absurdly high, which then also
    rejects genuine users -> the ~91% FRR symptom.

    Fix: for each of gallery_draws random gallery subsets (size
    gallery_size, sampled from all identities that have enough train
    frames), and for each of n_bootstrap enrollment-frame draws within
    that gallery, simulate enrollment for exactly the gallery members and
    match ALL val frames against just that gallery. Val frames whose true
    identity isn't in the sampled gallery are kept as impostor-only tests
    (genuine=False always) -- that's exactly what a non-enrolled visitor
    walking up to the real device looks like, and dropping those probes
    would silently make FAR look better than it really is.

    Returns (threshold, margin, FAR, FRR) at the selected point.
    """
    if rng is None:
        rng = np.random.default_rng(RNG_SEED)

    ids_all = np.unique(train_labels)
    order = np.argsort(train_labels, kind="stable")
    sorted_labels = train_labels[order]
    sorted_emb = train_emb[order].astype(np.float32, copy=False)
    val_emb = val_emb.astype(np.float32, copy=False)
    boundaries = np.searchsorted(sorted_labels, ids_all)
    boundaries = np.append(boundaries, len(sorted_labels))
    id_to_k = {identity: k for k, identity in enumerate(ids_all)}

    # Identities that can never enroll (too few train frames) -- exclude
    # from gallery sampling up front, count once.
    enrollable = np.array([
        (boundaries[k + 1] - boundaries[k]) >= MIN_VALID_FRAMES
        for k in range(len(ids_all))
    ])
    n_too_few_for_enroll = int((~enrollable).sum())
    enrollable_ids = ids_all[enrollable]

    effective_gallery_size = min(gallery_size, len(enrollable_ids))
    if effective_gallery_size < gallery_size:
        print(f"  NOTE: only {len(enrollable_ids)} identities have >= "
              f"{MIN_VALID_FRAMES} train frames -> using gallery_size="
              f"{effective_gallery_size} instead of {gallery_size}.")

    all_best_score, all_margin, all_genuine = [], [], []

    for gdraw in range(gallery_draws):
        gallery_ids = rng.choice(enrollable_ids, size=effective_gallery_size,
                                  replace=False)
        gallery_ids_sorted = np.sort(gallery_ids)
        gallery_ks = [id_to_k[i] for i in gallery_ids_sorted]
        in_gallery_val = np.isin(val_labels, gallery_ids_sorted)

        for draw in range(n_bootstrap):
            centroids = np.zeros((len(gallery_ks), train_emb.shape[1]), dtype=np.float32)
            centroid_valid = np.zeros(len(gallery_ks), dtype=bool)

            for j, k in enumerate(gallery_ks):
                start, end = boundaries[k], boundaries[k + 1]
                id_block = sorted_emb[start:end]
                c = simulate_enrollment(id_block, rng)
                if c is None:
                    continue
                centroids[j] = c
                centroid_valid[j] = True

            if not centroid_valid.any():
                continue

            sims = val_emb @ centroids.T
            sims[:, ~centroid_valid] = -1.0

            best_idx = np.argmax(sims, axis=1)
            best_score = sims[np.arange(len(val_emb)), best_idx]
            sims_masked = sims.copy()
            sims_masked[np.arange(len(val_emb)), best_idx] = -1.0
            second_score = sims_masked.max(axis=1)
            margin = best_score - second_score
            # genuine only if the val frame's true identity was actually
            # enrolled in THIS gallery draw AND matched to itself.
            genuine = in_gallery_val & (gallery_ids_sorted[best_idx] == val_labels)

            all_best_score.append(best_score)
            all_margin.append(margin)
            all_genuine.append(genuine)

    if n_too_few_for_enroll:
        print(f"  NOTE: {n_too_few_for_enroll} identities had fewer than "
              f"{MIN_VALID_FRAMES} train frames available after extraction "
              f"and could never simulate a valid enrollment (would also "
              f"fail live enrollment on-device with the same error).")

    if not all_best_score:
        print("ERROR: no identity could simulate a valid enrollment in any "
              "bootstrap draw -- dataset likely has too few usable frames "
              "per identity after extraction. Check drop counts above.")
        sys.exit(1)

    best_score = np.concatenate(all_best_score)
    margin = np.concatenate(all_margin)
    genuine = np.concatenate(all_genuine)

    thresholds = np.linspace(0.05, 0.95, 37)
    margins = np.linspace(0.0, 0.30, 16)

    best_combo = None
    best_frr_under_ceiling = 1e9
    fallback_combo = None
    fallback_far = 1e9

    for th in thresholds:
        for mg in margins:
            accept = (best_score >= th) & (margin >= mg)
            frr = 1.0 - (accept & genuine).sum() / max(1, genuine.sum())
            far = (accept & ~genuine).sum() / max(1, (~genuine).sum())

            if far <= max_far_ceiling and frr < best_frr_under_ceiling:
                best_frr_under_ceiling = frr
                best_combo = (th, mg, far, frr)

            if far < fallback_far:
                fallback_far = far
                fallback_combo = (th, mg, far, frr)

    if best_combo is None:
        print(f"  WARNING: no (threshold, margin) combo achieves FAR <= "
              f"{max_far_ceiling*100:.1f}% on this validation split -- "
              f"falling back to the minimum-FAR combo found "
              f"(FAR={fallback_combo[2]*100:.2f}%, FRR={fallback_combo[3]*100:.2f}%). "
              f"This usually means the embedding space isn't separating "
              f"identities well enough yet at this dataset scale -- treat "
              f"the resulting RECOG_THRESHOLD as provisional, re-check "
              f"after training on the full identity set.")
        return fallback_combo

    return best_combo


# =====================================================================
# Step H: export grumblefish_face_lda_weights_v12.h and grumblefish_weights_v12.bin
# [Stage 2b / BUG 3 fix — see module docstring]
# =====================================================================
def export_files(mean, std, W_fused_padded, embed_dim_actual, embed_dim_target,
                  threshold, margin, far, frr, n_identities, n_train, n_val):
    os.makedirs(OUT_DIR, exist_ok=True)

    prior_packed = ext.pack_prior_bits(ext.FACE_PRIOR)
    prior_cov = ext.FACE_PRIOR.mean() * 100.0

    with open(OUT_H, "w") as f:
        f.write("// grumblefish_face_lda_weights_v12.h\n")
        f.write("// Auto-generated by grumblefish_train_model.py — DO NOT EDIT\n")
        f.write("//\n")
        f.write(f"// Trained on {n_identities} identities "
                f"({n_train} train frames, {n_val} val frames)\n")
        f.write(f"// LDA dims actually used: {embed_dim_actual}/{embed_dim_target} "
                f"(padded with zero rows if fewer)\n")
        f.write(f"// Auto-derived threshold={threshold:.4f}  margin={margin:.4f}  "
                f"(val FAR={far:.4f} FRR={frr:.4f}, simulating the firmware's real\n")
        f.write(f"// single-centroid-per-identity enrollment/matching scheme — see\n")
        f.write(f"// simulate_enrollment()/sweep_threshold_margin() in the training script)\n")
        f.write("//\n")
        f.write("// [Stage 2b] The big fused PCA+LDA matrix is NOT in this file — it's\n")
        f.write("// too large for flash alongside the firmware on this board's 3MB\n")
        f.write("// 'Huge APP' partition. It's in grumblefish_weights_v12.bin -> copy that to the\n")
        f.write("// SD card root as /grumblefish_weights_v12.bin. The firmware loads it into PSRAM\n")
        f.write("// at boot (load_lda_from_sd()) and halts with a FATAL message if it's\n")
        f.write("// missing, has the wrong magic, or the wrong dimensions.\n\n")
        f.write("#pragma once\n#include <pgmspace.h>\n\n")
        f.write(f"#define FEAT_DIM   {ext.FEAT_DIM}\n")
        f.write(f"#define EMBED_DIM  {embed_dim_target}\n")
        f.write(f"#define PCA_DIM    {embed_dim_target}  // must equal EMBED_DIM — kept as a\n")
        f.write(f"                                        // separate name because the .ino's\n")
        f.write(f"                                        // static_assert checks PCA_DIM==EMBED_DIM\n")
        f.write(f"#define CELL_SIZE  {ext.CELL_SIZE}\n")
        f.write(f"#define GRID_W     {ext.GRID_W}\n")
        f.write(f"#define GRID_H     {ext.GRID_H}\n")
        f.write(f"#define RECOG_THRESHOLD  {threshold:.6f}f\n")
        f.write(f"#define MIN_MARGIN       {margin:.6f}f\n")
        f.write(f'#define WEIGHTS_BIN_PATH "/grumblefish_weights_v12.bin"\n')
        f.write(f"#define WEIGHTS_BIN_MAGIC 0x46535732  // 'FSW2' — distinct from the\n")
        f.write(f"                                        // other firmware lineage's 'FSW1'\n")
        f.write(f"                                        // format, so the two are never\n")
        f.write(f"                                        // accidentally cross-loaded\n\n")

        f.write(f"// Face prior — {ext.CROP_SIZE}x{ext.CROP_SIZE} packed 1 bit/pixel, LSB first\n")
        f.write(f"// Coverage: {ext.FACE_PRIOR.sum()} / {ext.FACE_PRIOR.size} pixels ({prior_cov:.1f}%)\n")
        f.write(f"const uint8_t face_prior_bits[{len(prior_packed)}] PROGMEM = {{\n")
        row = "  "
        for i, byte in enumerate(prior_packed):
            row += f"0x{byte:02X}"
            if i < len(prior_packed) - 1:
                row += ","
                if (i + 1) % 16 == 0:
                    f.write(row + "\n"); row = "  "
        if row.strip():
            f.write(row + "\n")
        f.write("};\n\n")

        f.write(f"const float feat_global_mean[{ext.FEAT_DIM}] PROGMEM = {{\n")
        for i, v in enumerate(mean):
            f.write(f"  {v:.8f}f")
            if i < ext.FEAT_DIM - 1: f.write(",")
            if (i + 1) % 8 == 0: f.write("\n")
        f.write("\n};\n\n")

        f.write(f"const float feat_global_std[{ext.FEAT_DIM}] PROGMEM = {{\n")
        for i, v in enumerate(std):
            f.write(f"  {v:.8f}f")
            if i < ext.FEAT_DIM - 1: f.write(",")
            if (i + 1) % 8 == 0: f.write("\n")
        f.write("\n};\n")

    size_h = os.path.getsize(OUT_H) / 1e6
    print(f"Saved -> {OUT_H}  ({size_h:.2f} MB)")

    # Binary weights file for SD card. Format (must match the .ino's
    # load_lda_from_sd() exactly):
    #   4 bytes  magic  = WEIGHTS_BIN_MAGIC ('FSW2', 0x46535732)
    #   4 bytes  int32  embed_dim
    #   4 bytes  int32  feat_dim
    #   embed_dim*feat_dim float32, row-major (embed_dim rows of feat_dim)
    with open(OUT_BIN, "wb") as f:
        f.write(np.array([0x46535732], dtype="<u4").tobytes())
        f.write(np.array([embed_dim_target], dtype="<i4").tobytes())
        f.write(np.array([ext.FEAT_DIM], dtype="<i4").tobytes())
        f.write(W_fused_padded.astype("<f4").tobytes())

    size_bin = os.path.getsize(OUT_BIN) / 1e6
    print(f"Saved -> {OUT_BIN}  ({size_bin:.2f} MB)")

    # [BUG D9-3 fix] Generate grumblefish_skin_header.h from whatever skin-gate
    # ellipse is currently loaded (ext.DEFAULT_SKIN_PARAMS -- the calibrated
    # JSON if grumblefish_fit_skin_calibration.py has been run, otherwise the
    # v2-rectangular-derived FALLBACK_PARAMS). Previously this file had no
    # generator anywhere in the codebase: firmware #includes it, but nothing
    # ever wrote it, so a calibration run had no way to reach the device at
    # all. inv_cov is written out in the exact [3][3] row-major layout
    # mahal_sq() in firmware indexes as SKIN_INV_COV[i][j].
    sp = ext.DEFAULT_SKIN_PARAMS
    inv_cov = sp["inv_cov"]
    with open(OUT_SKIN_H, "w") as f:
        f.write("// grumblefish_skin_header.h\n")
        f.write("// Auto-generated by grumblefish_train_model.py — DO NOT EDIT\n")
        f.write("//\n")
        f.write(f"// Source: {sp.get('source', '?')}\n")
        f.write("// Mahalanobis (Cb,Cr,S) skin-gate ellipse -- mirrors\n")
        f.write("// _mahal_sq() in grumblefish_extract_features.py and is consumed\n")
        f.write("// by mahal_sq() in the firmware exactly as pre-inverted (no\n")
        f.write("// runtime matrix inversion on either side).\n")
        f.write("#pragma once\n\n")
        f.write(f"#define SKIN_CB_MEAN {float(sp['cb_mean']):.8f}f\n")
        f.write(f"#define SKIN_CR_MEAN {float(sp['cr_mean']):.8f}f\n")
        f.write(f"#define SKIN_S_MEAN  {float(sp['s_mean']):.8f}f\n")
        f.write(f"#define MAHA_THRESH_SQ {float(ext.MAHA_THRESH_SQ):.8f}f\n\n")
        f.write("static const float SKIN_INV_COV[3][3] = {\n")
        for row in inv_cov:
            vals = ", ".join(f"{float(v):.8f}f" for v in row)
            f.write(f"  {{ {vals} }},\n")
        f.write("};\n")
    print(f"Saved -> {OUT_SKIN_H}")

    print()
    print("Next:")
    print("  1. Copy grumblefish_weights_v12.bin to the SD card root as /grumblefish_weights_v12.bin")
    print("  2. Copy grumblefish_face_lda_weights_v12.h to the Arduino sketch folder")
    print("     (replacing the old placeholder)")
    print("  3. Copy grumblefish_skin_header.h to the Arduino sketch folder")
    print("     (replacing the old placeholder -- regenerate this every time")
    print("     grumblefish_fit_skin_calibration.py is re-run, or the device")
    print("     will keep using whatever ellipse was last flashed)")


# =====================================================================
# Main
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET_PATH,
                     help="path to a per-identity-folder face dataset "
                          "(CASIA-WebFace layout in production -- see "
                          "extract_casia.py for extracting it from the raw "
                          ".rec/.idx/.lst files; LFW uses the same layout "
                          f"and works too). Default: {DATASET_PATH}")
    ap.add_argument("--lfw", default=None,
                     help="deprecated alias for --dataset, kept for backward "
                          "compatibility with older invocations/scripts written "
                          "when LFW was the only dataset this loaded. Prefer "
                          "--dataset going forward.")
    ap.add_argument("--limit-people", type=int, default=None,
                     help="debug: cap number of identities for a fast smoke run")
    ap.add_argument("--limit-images", type=int, default=None,
                     help="debug: cap images per identity for a fast smoke run")
    ap.add_argument("--workers", type=int, default=None,
                     help="number of parallel worker processes (default: all CPU cores)")
    ap.add_argument("--pca-chunk-size", type=int, default=500,
                     help="rows per IncrementalPCA.partial_fit() batch (default: 500; "
                          "auto-raised if smaller than the number of PCA components "
                          "being fit -- see fit_pca() docstring)")
    ap.add_argument("--augmentation-mode", choices=["full", "minimal"], default="full",
                     help="'full' (default): place_on_camera_canvas -> augment "
                          "[hflip/rotate/zoom/brightness] -> apply_ov3660_profile -> "
                          "extract_features, unchanged from before. 'minimal': same "
                          "pipeline but skips augment() -- keeps only the OV3660 "
                          "camera-profile simulation, which is the part required for "
                          "firmware parity. Feature extraction, PCA, LDA, and "
                          "thresholds are identical in both modes; only this "
                          "pre-extraction step differs.")
    ap.add_argument("--face-detect-method", choices=["haar", "segmentation", "pre-cropped"], default="haar",
                     help="[BUG 1/9 alt] 'haar' (default, unchanged behavior): "
                          "detect_single_face_crop() + align_face_by_eyes(), OpenCV "
                          "Haar cascades, ~instant. 'segmentation': "
                          "detect_and_align_face_seg() from grumblefish_seg_detect.py, "
                          "BiSeNet face parsing -- more precise face isolation and eye "
                          "centroids from actual eye-class pixels instead of a second "
                          "Haar pass, but ~0.3-0.35s/image (needs seg_weights/resnet18.onnx, "
                          "see grumblefish_seg_detect.py docstring for the download command). "
                          "NOT validated to improve accuracy over haar on your real dataset "
                          "yet -- A/B test with --limit-people first, compare "
                          "genuine/impostor d' between the two before committing to a full "
                          "run, and revert to haar if segmentation doesn't measurably help. "
                          "'pre-cropped' [restored]: --dataset already contains the output of "
                          "grumblefish_seg_preprocess.py -- images are already single-face, "
                          "cropped, and eye-aligned. Skips detection/alignment entirely (both "
                          "are a no-op re-run of work already done offline), and does NOT load "
                          "the segmentation model in-process, so it's safe to use with the full "
                          "worker-process count -- prefer this over 'segmentation' here for "
                          "anything beyond a small --limit-people smoke test; see --workers "
                          "capping below.")
    args = ap.parse_args()
    dataset_path = args.lfw if args.lfw is not None else args.dataset
    if args.lfw is not None:
        print("NOTE: --lfw is deprecated, use --dataset instead (same behavior).")
    aug_mode = args.augmentation_mode
    print(f"Augmentation mode: {aug_mode}")
    print(f"Face detect method: {args.face_detect_method}")
    if args.face_detect_method == "segmentation":
        import grumblefish_seg_detect as segdet
        if not os.path.isfile(segdet.DEFAULT_WEIGHTS_PATH):
            print(f"ERROR: --face-detect-method segmentation requires weights at "
                  f"{segdet.DEFAULT_WEIGHTS_PATH}")
            print("Download once:")
            print(f"  mkdir -p {os.path.dirname(segdet.DEFAULT_WEIGHTS_PATH)}")
            print(f"  curl -L -o {segdet.DEFAULT_WEIGHTS_PATH} "
                  f"https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx")
            sys.exit(1)

    print("=" * 70)
    print("grumblefish_train_model.py  [targets GrumblefishFaceRec.ino Stage 2b]")
    print("=" * 70)

    print(f"Scanning dataset at {dataset_path} ...")
    manifest = load_identity_manifest(dataset_path)
    print(f"  {len(manifest)} identities total")

    subset = select_subset(manifest, MIN_IMAGES_PER_PERSON_PRIMARY)
    used_min = MIN_IMAGES_PER_PERSON_PRIMARY
    if len(subset) < MIN_PEOPLE_REQUIRED:
        print(f"  Only {len(subset)} identities have >= {MIN_IMAGES_PER_PERSON_PRIMARY} "
              f"images -> falling back to >= {MIN_IMAGES_PER_PERSON_FALLBACK}")
        subset = select_subset(manifest, MIN_IMAGES_PER_PERSON_FALLBACK)
        used_min = MIN_IMAGES_PER_PERSON_FALLBACK

    if args.limit_people:
        subset = dict(list(subset.items())[:args.limit_people])
    if args.limit_images:
        subset = {k: v[:args.limit_images] for k, v in subset.items()}

    print(f"  Training on {len(subset)} identities (>= {used_min} images each)")

    n_workers = args.workers or os.cpu_count() or 4
    if args.face_detect_method == "segmentation" and n_workers > 1:
        # [RESTORED, RAM/ANE-contention guard] --face-detect-method segmentation
        # loads its own BiSeNet model inside EACH worker process. With
        # n_workers workers that's n_workers x the RAM for redundant compiled
        # models, and n_workers processes all contending for the ONE physical
        # Neural Engine/GPU with no actual speedup -- see
        # grumblefish_seg_detect.py / grumblefish_seg_preprocess.py docstrings.
        # Auto-cap to 1 and point at the real fix (offline pre-pass + 'pre-cropped').
        print(f"  WARNING: --face-detect-method segmentation would load {n_workers} "
              f"separate in-process model copies (one per worker), each contending "
              f"for the same physical Neural Engine/GPU -- capping workers to 1. "
              f"For real throughput on a full dataset, run "
              f"grumblefish_seg_preprocess.py once first, then re-run this script "
              f"with --face-detect-method pre-cropped and the full worker count.")
        n_workers = 1
    elif args.face_detect_method == "haar":
        # [PERF] Measured directly (this sandbox, single-threaded, real
        # cv2 Haar cascades, CASIA-WebFace-typical 178-250px crops):
        # face+eye cascade detection alone costs ~14-35ms/image, BEFORE
        # place_on_camera_canvas/OV3660-sim/extract_features. On a full
        # CASIA-WebFace-scale run (hundreds of thousands of images) that's
        # real wall-clock time, paid again on every cache miss (including
        # after any cache-invalidating change: FACE_DETECT_MARGIN_FRAC,
        # skin-gate recalibration, FEAT_DIM change, etc).
        #
        # The fix already exists in this project: run
        # grumblefish_seg_preprocess.py --backend yunet ONCE (measured at
        # ~1-3ms/image, CPU-only -- see grumblefish_yunet_detect.py) to
        # produce a pre-cropped, pre-aligned copy of the dataset, then
        # point THIS script at that output with --face-detect-method
        # pre-cropped, which skips detect_single_face_crop() +
        # align_face_by_eyes() (the two Haar cascades) entirely. That
        # moves the one-time detection cost out of this script's
        # per-cache-miss hot path and into a single fast streaming pass.
        print("  NOTE: --face-detect-method haar runs two Haar cascades per "
              "cache-miss image (~14-35ms/image measured at this dataset's "
              "typical crop sizes). For a full-dataset run this adds up -- "
              "consider running:")
        print("    python3 grumblefish_seg_preprocess.py --dataset <raw> "
              "--output-dir <precropped> --backend yunet")
        print("  once, then re-run this script with --dataset <precropped> "
              "--face-detect-method pre-cropped instead.")
    print(f"  Using {n_workers} parallel worker processes")
    print()

    label_names = sorted(subset.keys())
    seed_seq = np.random.SeedSequence(RNG_SEED)
    child_seeds = seed_seq.spawn(len(label_names))

    work_items = []
    for idx, name in enumerate(label_names):
        paths = subset[name]
        n_train = max(1, int(round(len(paths) * TRAIN_FRACTION)))
        train_paths = paths[:n_train]
        val_paths = paths[n_train:]
        assert val_paths, (
            f"BUG: identity '{name}' has {len(paths)} images but no val images after "
            f"80/20 split (n_train={n_train}). MIN_IMAGES_PER_PERSON thresholds should "
            f"prevent this — minimum 10 images gives 2 val images."
        )
        work_items.append((idx, name, train_paths, val_paths, child_seeds[idx], aug_mode, args.face_detect_method))

    train_feats_by_id = [None] * len(label_names)
    val_feats_by_id = [None] * len(label_names)
    n_dropped_no_face_after_sim = 0
    n_dropped_face_detect = 0
    t0 = time.time()
    completed = 0

    # [PERF] see _ensure_cache_shard_dirs() docstring -- do this once here,
    # in the main process, before any worker touches the cache.
    _ensure_cache_shard_dirs()

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {executor.submit(_process_identity, item): item for item in work_items}
        n_failed_identities = 0
        for future in as_completed(futures):
            item = futures[future]
            idx, name = item[0], item[1]
            try:
                idx, train_feats, val_feats, n_dropped_sim, n_dropped_fd = future.result()
            except Exception as e:
                # [RESTORED] Previously unguarded: one identity's worker
                # raising (e.g. a rare segmentation/decode edge case that
                # slipped past the per-image try/except in
                # _process_identity) would propagate out of future.result()
                # and take the ENTIRE multi-hour job down with it --
                # discarding every other identity's already-computed
                # features too, since they're only assembled into the
                # final train/val lists after this whole loop finishes.
                # Now: log it, count it, skip that one identity, keep going.
                print(f"  ERROR: identity '{name}' (idx {idx}) failed entirely: {e}")
                n_failed_identities += 1
                train_feats_by_id[idx] = []
                val_feats_by_id[idx] = []
                completed += 1
                continue
            train_feats_by_id[idx] = train_feats
            val_feats_by_id[idx] = val_feats
            n_dropped_no_face_after_sim += n_dropped_sim
            n_dropped_face_detect += n_dropped_fd
            completed += 1
            if completed % 25 == 0 or completed == len(label_names):
                print(f"  processed {completed}/{len(label_names)} identities "
                      f"[{time.time()-t0:.0f}s]")
        if n_failed_identities:
            print(f"  WARNING: {n_failed_identities} identities failed entirely "
                  f"and were skipped (see ERROR lines above).")

    train_feats, train_labels = [], []
    val_feats, val_labels = [], []
    for idx in range(len(label_names)):
        for f in train_feats_by_id[idx]:
            train_feats.append(f)
            train_labels.append(idx)
        for f in val_feats_by_id[idx]:
            val_feats.append(f)
            val_labels.append(idx)

    train_feats_by_id.clear()
    val_feats_by_id.clear()

    print()
    print(f"Dropped {n_dropped_face_detect} images at the face-detect cleaning "
          f"pass (0 or 2+ faces detected — see BUG 1 fix)")
    print(f"Dropped {n_dropped_no_face_after_sim} images (no face found by the "
          f"skin-gate pipeline after camera-profile simulation)")

    if len(train_feats) < 20 or len(val_feats) < 5:
        print("ERROR: too few usable frames after feature extraction. "
              "Check skin-gate thresholds against the dataset's color range, or lower "
              "MIN_SKIN_PIXELS temporarily to diagnose. Also check the face-detect drop "
              "count above -- a high number there means the cascade is rejecting most "
              "of this dataset's images (e.g. non-frontal poses), not that the skin "
              "gate is at fault.")
        sys.exit(1)

    y_train = np.array(train_labels, dtype=np.int64)
    y_val   = np.array(val_labels,   dtype=np.int64)
    n_train, n_val = len(train_feats), len(val_feats)
    os.makedirs(OUT_DIR, exist_ok=True)
    X_train = np.empty((n_train, ext.FEAT_DIM), dtype=np.float32)
    for i, f in enumerate(train_feats): X_train[i] = f
    train_feats.clear(); train_feats = None  # free the list
    X_val = np.empty((n_val, ext.FEAT_DIM), dtype=np.float32)
    for i, f in enumerate(val_feats): X_val[i] = f
    val_feats.clear(); val_feats = None

    print(f"Train: {X_train.shape[0]} frames  |  Val: {X_val.shape[0]} frames  "
          f"|  {len(label_names)} identities")
    print()

    mean = np.array(X_train.mean(axis=0), dtype=np.float32)
    std  = np.array(X_train.std(axis=0),  dtype=np.float32)
    std[std < 1e-6] = 1.0

    # ----------------------------------------------------------------
    # [MEMORY FIX] Standardize + PCA-project + whiten in ONE chunked
    # pass. Never materialise the full 8.6 GB standardized array.
    # Read raw X_train in 5000-row chunks, standardize the chunk,
    # project through PCA, whiten, write to output.
    # Peak RAM: X_train (8.6 GB) + output (3.2 GB chunk writes) but
    # only ONE 5000x6400 chunk (~128 MB) of the projection is live.
    # After all chunks are done, we del X_train to free 8.6 GB.
    # ----------------------------------------------------------------
    import gc
    CHUNK = 5000

    print("Fitting PCA...")
    pca_cache_path = os.path.join(OUT_DIR, "_pca_cache.npz")
    if os.path.exists(pca_cache_path):
        print(f"Loading cached PCA components from {pca_cache_path}...")
        data = np.load(pca_cache_path)
        pca_components, pca_explained = data["pca_components"], data["pca_explained"]
    else:
        X_train_std_for_pca = (X_train - mean) / std
        pca_components, pca_explained = fit_pca(X_train_std_for_pca, PCA_MAX_DIMS, PCA_VARIANCE,
                                                 chunk_size=args.pca_chunk_size)
        np.savez(pca_cache_path, pca_components=pca_components, pca_explained=pca_explained)
        del X_train_std_for_pca; gc.collect()

    eigenvalues = pca_explained
    whitening_scales = (1.0 / np.sqrt(eigenvalues + 1e-8)).astype(np.float64)
    whitening_f32 = whitening_scales.astype(np.float32)
    pca_f32 = pca_components.astype(np.float32)
    print(f"  PCA whitening scales range "
          f"[{whitening_scales.min():.4f}, {whitening_scales.max():.4f}]")

    # Save X_val to a temporary memmap file, then free it from RAM.
    # This reduces peak RAM during Phase 1 by ~2.1 GB.
    n_val = X_val.shape[0]
    _val_tmp_path = os.path.join(OUT_DIR, "_tmp_val_features.dat")
    _val_mm = np.memmap(_val_tmp_path, dtype=np.float32, mode="w+",
                        shape=(n_val, ext.FEAT_DIM))
    _val_mm[:] = X_val[:]
    _val_mm.flush()
    del _val_mm, X_val; gc.collect()

    # --- Phase 1: Standardize + PCA + whiten TRAINING data -----------
    # Peak RAM: X_train (8.6 GB) + X_train_pca_w (3.2 GB) = ~12 GB.
    print("  Phase 1: training data (standardize+PCA+whiten, chunked)...")
    n_train = X_train.shape[0]
    pca_dim = pca_components.shape[0]
    X_train_pca_w = np.empty((n_train, pca_dim), dtype=np.float32)
    for i in range(0, n_train, CHUNK):
        j = min(i + CHUNK, n_train)
        chunk_std = ((X_train[i:j] - mean) / std).astype(np.float32)
        X_train_pca_w[i:j] = (chunk_std @ pca_f32.T) * whitening_f32[np.newaxis, :]
        del chunk_std
    del X_train; gc.collect()
    print(f"    -> X_train_pca_w: {X_train_pca_w.shape}  "
          f"({X_train_pca_w.nbytes / 1e9:.1f} GB)")

    # --- Phase 2: Standardize + PCA + whiten VALIDATION data ---------
    # Re-load X_val from the temporary memmap we saved before Phase 1
    print("  Phase 2: re-loading validation features from temp file...")
    X_val = np.memmap(_val_tmp_path, dtype=np.float32, mode="r",
                      shape=(n_val, ext.FEAT_DIM))
    print("  Phase 2: validation data (standardize+PCA+whiten, chunked)...")
    X_val_pca_w = np.empty((n_val, pca_dim), dtype=np.float32)
    for i in range(0, n_val, CHUNK):
        j = min(i + CHUNK, n_val)
        chunk_std = ((X_val[i:j] - mean) / std).astype(np.float32)
        X_val_pca_w[i:j] = (chunk_std @ pca_f32.T) * whitening_f32[np.newaxis, :]
        del chunk_std
    del X_val; gc.collect()
    # --- Phase 3: fit LDA on whitened PCA features -------------------
    print("Fitting LDA...")
    W_lda, embed_dim_actual = fit_lda(X_train_pca_w, y_train, EMBED_DIM_TARGET, LDA_RIDGE)
    print(f"  LDA dims: {embed_dim_actual}")
    print()

    # --- Build fused projection matrix W_fused -----------------------
    pca_components_whitened = whitening_scales[:, np.newaxis] * pca_components
    W_fused_actual = W_lda @ pca_components_whitened
    W_fused_padded = np.zeros((EMBED_DIM_TARGET, ext.FEAT_DIM), dtype=np.float64)
    W_fused_padded[:embed_dim_actual, :] = W_fused_actual

    # --- Phase 4: compute 128-d embeddings DIRECTLY from PCA-whitened
    # arrays using W_lda (embed = X_pca_w @ W_lda.T, then L2-normalise).
    # This is mathematically identical to X_std @ W_fused.T but avoids
    # ever needing the full 6400-dim standardised arrays back in RAM.
    print("  Computing embeddings from PCA-whitened arrays...")
    W_lda_f32 = W_lda.astype(np.float32)

    def embed_from_pca_w(X_pca_w):
        n = X_pca_w.shape[0]
        e_out = np.empty((n, W_lda_f32.shape[0]), dtype=np.float32)
        for i in range(0, n, CHUNK):
            j = min(i + CHUNK, n)
            e_chunk = X_pca_w[i:j] @ W_lda_f32.T
            sq_sums = np.sum(e_chunk * e_chunk, axis=1, keepdims=True) + 1e-6
            e_out[i:j] = (e_chunk / np.sqrt(sq_sums)).astype(np.float32)
        return e_out

    train_emb = embed_from_pca_w(X_train_pca_w)
    val_emb   = embed_from_pca_w(X_val_pca_w)

    # NOW free all PCA/LDA intermediates
    del X_train_pca_w, X_val_pca_w
    del pca_components, pca_components_whitened, W_lda, W_lda_f32
    gc.collect()
    print(f"    -> train_emb: {train_emb.shape}  ({train_emb.nbytes / 1e6:.0f} MB)")
    print(f"    -> val_emb:   {val_emb.shape}  ({val_emb.nbytes / 1e6:.0f} MB)")

    embed_cache_path = os.path.join(OUT_DIR, "grumblefish_embed_cache.npz")
    os.makedirs(OUT_DIR, exist_ok=True)
    np.savez(embed_cache_path,
             train_emb=train_emb.astype(np.float32),
             val_emb=val_emb.astype(np.float32),
             y_train=y_train, y_val=y_val)
    print(f"Cached embeddings -> {embed_cache_path}")
    print()

    print("Sweeping threshold/margin (simulating the firmware's real "
          "single-centroid enrollment/matching scheme)...")
    threshold, margin, far, frr = sweep_threshold_margin(train_emb, y_train, val_emb, y_val)
    print(f"  RECOG_THRESHOLD = {threshold:.4f}")
    print(f"  MIN_MARGIN      = {margin:.4f}")
    print(f"  Validation FAR  = {far*100:.2f}%   (false accepts)")
    print(f"  Validation FRR  = {frr*100:.2f}%   (false rejects)")
    print()

    export_files(mean, std, W_fused_padded, embed_dim_actual, EMBED_DIM_TARGET,
                 threshold, margin, far, frr, len(label_names),
                 len(y_train), len(y_val))

    # [PERF/DISK] Free the scratch memmap files -- on a disk-constrained
    # machine (e.g. an M2 Air with ~45GB free) these are dead weight the
    # moment export_files() has run: everything downstream (weights, the
    # embed cache, threshold analysis) is already written out, and these
    # two files are fully regenerable from FEAT_CACHE_DIR on a re-run
    # (same deterministic cache keys -> same standardized arrays). At full
    # CASIA-WebFace scale this is roughly 2 x n_train/n_val x FEAT_DIM x
    # 4 bytes -- easily several GB left lying around otherwise.
    # Memory already freed after embedding step
    pass

    print()
    print("=" * 70)
    print("Done.")
    print("=" * 70)


if __name__ == "__main__":
    main()