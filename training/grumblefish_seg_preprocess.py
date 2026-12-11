"""
grumblefish_seg_preprocess.py
==========================================
STREAMING, DISK-SAFE, RAM-SAFE segmentation preprocessing pass.

For each image in your raw dataset (VGGFace2/CASIA-WebFace layout: one
subfolder per identity):
    1. read the original file
    2. run it through BiSeNet segmentation (detect_and_align_face_seg)
    3. save the small, aligned, already-cropped result
    4. verify the saved file is good
    5. DELETE THE ORIGINAL

...one image at a time (well: one BATCH at a time -- see below), so disk
usage never has to hold "the whole raw dataset + the whole processed
dataset" at once. On a 25GB-free machine, that distinction is the whole
game: VGGFace2/CASIA-WebFace raw is tens of GB; this script's peak extra
disk usage is roughly "one batch of originals + one batch of outputs",
not "the entire dataset twice".

################################################################
# THIS SCRIPT PERMANENTLY DELETES YOUR ORIGINAL DATASET FILES. #
################################################################
Run with --dry-run first. Keep an independent backup (external drive,
cloud, the original download archive) of the raw dataset before running
this for real -- deletion happens on your only local copy and cannot be
undone by this script. This is on you to keep a backup of; the script
only protects you from ITS OWN bugs (verify-before-delete, resumable
manifest), not from "I didn't back up the download".

WHY ONE SHARED MODEL INSTEAD OF grumblefish_train_model.py's
ProcessPoolExecutor PATTERN
-------------------------------------------------------------
grumblefish_train_model.py's --face-detect-method segmentation runs the
model INSIDE each of os.cpu_count() worker PROCESSES -- each process
loads its own independent copy of the compiled CoreML model. On your
16GB Mac that's real risk of memory pressure, and the Neural Engine is a
single physical block of silicon anyway: N processes hitting it doesn't
speed anything up, it just contends for the same hardware while paying
N times the RAM cost. This script loads the model exactly ONCE, in the
main process, and uses a small THREAD pool only for I/O (disk read/
decode/resize/save, which release the GIL) around that one shared
session -- and batches multiple images into each inference call (see
parse_face_classes_batch() in grumblefish_seg_detect.py) so CoreML's
per-call dispatch overhead is paid once per batch, not once per image.

AFTER THIS FINISHES
-------------------------------------------------------------
Point grumblefish_train_model.py at the OUTPUT directory with
--face-detect-method pre-cropped (not "segmentation" -- that would
re-run the model again per-image inside worker processes, which is both
redundant and reintroduces the exact RAM problem this script avoids):

    python3 grumblefish_train_model.py \\
        --dataset ./seg_preprocessed \\
        --face-detect-method pre-cropped

USAGE
-----
    python3 grumblefish_seg_preprocess.py \\
        --dataset ~/Desktop/esp32_intern/datasets/vggface2/train \\
        --output-dir ./seg_preprocessed \\
        --dry-run          # ALWAYS do this run first

    python3 grumblefish_seg_preprocess.py \\
        --dataset ~/Desktop/esp32_intern/datasets/vggface2/train \\
        --output-dir ./seg_preprocessed
        # for real, once the dry run output looks right

Safe to Ctrl-C and re-run: a manifest file tracks completed images, and
"original already gone + output already exists" is treated as done, not
reprocessed.

BUGS FOUND AND FIXED IN THIS PASS
----------------------------------
BUG-SP1  _load_manifest() treated EVERY status (including read_error,
         verify_failed, save_error) as permanently done, so any transient
         failure -- a one-off disk hiccup, a momentary I/O error -- would
         silently and permanently drop that image from the dataset on
         every future run, even though its original file was never
         deleted (deletion only happens after a successful save+verify).
         Fixed: only genuinely terminal, deterministic outcomes (ok,
         no_face, multi_face_N, already_done) count as "done" for resume
         purposes; transient failures are retried automatically next run.

BUG-SP2  A batch-level inference failure (e.g. the shared model call
         itself raising) was recorded as status "no_face" for every image
         in that batch -- indistinguishable from a real "no face
         detected" result, which corrupted the no_face count AND (via
         BUG-SP1) would have permanently dropped perfectly good photos.
         Fixed: batch failures get their own "batch_error" status, kept
         out of the terminal/done set by the BUG-SP1 fix so they're
         retried automatically.

BUG-SP3  The batch_error manifest write referenced the exception variable
         `e` outside the `except ... as e:` block that bound it -- Python
         implicitly deletes that name at the end of the except block, so
         this would have raised UnboundLocalError the first time a batch
         actually failed (i.e. exactly when you'd most need the error
         message written to the manifest). Fixed: the message is captured
         into a plain string variable inside the except block.
"""

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grumblefish_seg_detect import (
    detect_and_align_face_seg,
    parse_face_classes_batch,
    IDENTITY_CLASSES,
    SKIN_CLASS,
    LEYE_CLASS,
    REYE_CLASS,
    DEFAULT_WEIGHTS_PATH as BISENET_DEFAULT_WEIGHTS_PATH,
    _get_session,
    _ensure_rgb_uint8,
    FACE_DETECT_MARGIN_FRAC,
    MIN_IDENTITY_PIXEL_FRAC,
    MIN_COMPONENT_AREA_FRAC,
    TARGET_EYE_FRAC,
    _largest_components_area_fracs,
)
# [PERF] --backend yunet path: BiSeNet-512 at ~3.6-3.8 img/s was measured
# to be CoreML-fragmentation-bound (only ~24% of the graph's nodes are
# CoreML-eligible; the rest round-trip to CPU -- see the module docstring
# in grumblefish_yunet_detect.py for the full diagnosis). YuNet does the
# same job (one face box + eye landmarks for alignment) at ~1-3ms/image,
# CPU-only, no fragmentation, no dynamic-shape ops to trip over. Import is
# lazy-safe: this module only needs cv2.FaceDetectorYN (OpenCV's own DNN
# backend), not onnxruntime, so it can't break the bisenet-only path.
from grumblefish_yunet_detect import (
    batch_detect_and_align_yunet,
    DEFAULT_WEIGHTS_PATH as YUNET_DEFAULT_WEIGHTS_PATH,
)

MANIFEST_NAME = ".seg_preprocess_manifest.jsonl"
IMG_EXTS = (".jpg", ".jpeg", ".png")

# [BUG-SP1 fix] Only these statuses represent a genuinely finished,
# deterministic outcome for a given image -- safe to skip forever on
# resume. read_error / verify_failed / save_error / batch_error are all
# TRANSIENT: the original file was never deleted for any of them (deletion
# only happens after a successful save+verify), so silently marking them
# "done" would permanently drop a real photo from the dataset the moment
# it hit a one-off disk hiccup, with no way to recover it on a re-run.
# Anything not in this set is retried automatically next run.
_TERMINAL_STATUSES_PREFIXES = ("ok", "no_face", "already_done", "multi_face")


# =====================================================================
# Storage-conscious save: original VGGFace2/CASIA photos are often
# larger than the working pipeline ever needs (place_on_camera_canvas
# just resizes again anyway -- see grumblefish_train_model.py). Capping
# the saved crop's longest side and using JPEG quality 90 shrinks output
# size substantially with no measurable effect on downstream features
# (which end up at 160x160 after several more resize/crop steps).
# =====================================================================
def _save_compact(crop_rgb_uint8: np.ndarray, out_path: str, max_side: int, jpeg_quality: int):
    h, w = crop_rgb_uint8.shape[:2]
    longest = max(h, w)
    if longest > max_side:
        scale = max_side / longest
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        img = Image.fromarray(crop_rgb_uint8).resize((new_w, new_h), Image.BILINEAR)
    else:
        img = Image.fromarray(crop_rgb_uint8)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path, format="JPEG", quality=jpeg_quality)


def _verify_saved(out_path: str) -> bool:
    """Read the just-written file back and confirm it actually decodes
    and has real content, before we let the caller delete the original.
    Cheap insurance against a truncated/corrupt write."""
    try:
        with Image.open(out_path) as im:
            im.verify()
        with Image.open(out_path) as im:
            arr = np.asarray(im.convert("RGB"))
        return arr.size > 0
    except Exception:
        return False


def _batch_detect_and_align(raw_images, margin_frac, backend="yunet", weights_path=None):
    """
    Dispatches to the selected detection backend. Both branches return the
    same contract: a list of (aligned_crop_rgb_uint8_or_None,
    n_faces_metric), one per input image, in order.

    backend="yunet" (default): grumblefish_yunet_detect.py -- fast
        (~1-3ms/image, CPU-only, no CoreML fragmentation). Recommended for
        full dataset runs; see grumblefish_yunet_detect.py's module
        docstring for the full BiSeNet-vs-YuNet diagnosis.
    backend="bisenet": the original per-pixel segmentation path, kept for
        A/B comparison or if you specifically need its segmentation-mask
        multi-face heuristic.

    weights_path: explicitly threaded through to the backend call (rather
    than relying on each backend function's own default) so a custom
    --weights-path actually takes effect on every batch call, not just the
    initial _get_session()/_get_detector() warm-up in main(). [BUG FIX]:
    previously the warm-up honored a custom weights_path but the per-batch
    calls below did not pass one through, silently falling back to each
    module's DEFAULT_WEIGHTS_PATH -- harmless when --weights-path was left
    at its default, but would have caused the session singleton to
    thrash (re-init every batch, since the singleton is keyed by
    weights_path) for anyone using a non-default path.
    """
    if backend == "yunet":
        wp = weights_path or YUNET_DEFAULT_WEIGHTS_PATH
        return batch_detect_and_align_yunet(raw_images, margin_frac, weights_path=wp)
    wp = weights_path or BISENET_DEFAULT_WEIGHTS_PATH
    return _batch_detect_and_align_bisenet(raw_images, margin_frac, weights_path=wp)


def _batch_detect_and_align_bisenet(raw_images, margin_frac, weights_path=BISENET_DEFAULT_WEIGHTS_PATH):
    """
    Batched equivalent of detect_and_align_face_seg() for a list of raw
    images -- one shared model call instead of one per image (see module
    docstring). Post-processing (bbox/eye-alignment math) is cheap CPU
    work done per-image afterward; only the expensive model forward pass
    is batched.
    """
    import cv2
    clean_images = [_ensure_rgb_uint8(im) for im in raw_images]
    masks = parse_face_classes_batch(clean_images, weights_path=weights_path)
    results = []
    for img, mask in zip(clean_images, masks):
        h, w = img.shape[:2]
        total = h * w
        identity_mask = np.isin(mask, IDENTITY_CLASSES)
        identity_frac = identity_mask.sum() / total
        if identity_frac < MIN_IDENTITY_PIXEL_FRAC:
            results.append((None, 0))
            continue

        skin_components = _largest_components_area_fracs(mask == SKIN_CLASS)
        n_faces = sum(1 for a in skin_components if a >= MIN_COMPONENT_AREA_FRAC)
        if n_faces != 1:
            results.append((None, n_faces))
            continue

        rows, cols = np.where(identity_mask)
        y0f, y1f = rows.min(), rows.max()
        x0f, x1f = cols.min(), cols.max()
        bw, bh = x1f - x0f, y1f - y0f
        mx, my = int(bw * margin_frac), int(bh * margin_frac)
        x0, y0 = max(0, x0f - mx), max(0, y0f - my)
        x1, y1 = min(w, x1f + mx), min(h, y1f + my)
        crop = img[y0:y1, x0:x1]
        crop_mask = mask[y0:y1, x0:x1]

        leye_px = np.argwhere(crop_mask == LEYE_CLASS)
        reye_px = np.argwhere(crop_mask == REYE_CLASS)
        if len(leye_px) < 5 or len(reye_px) < 5:
            results.append((crop, n_faces))
            continue

        ly, lx = leye_px.mean(axis=0)
        ry, rx = reye_px.mean(axis=0)
        if lx > rx:
            lx, rx = rx, lx
            ly, ry = ry, ly
        dx, dy = rx - lx, ry - ly
        angle = np.degrees(np.arctan2(dy, dx))
        eye_dist = np.hypot(dx, dy)
        if eye_dist < 1e-3:
            results.append((crop, n_faces))
            continue

        ch, cw = crop.shape[:2]
        target_dist = TARGET_EYE_FRAC * cw
        scale = float(np.clip(target_dist / eye_dist, 0.5, 2.0))
        cx, cy = (lx + rx) / 2.0, (ly + ry) / 2.0
        M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
        M[0, 2] += (cw * 0.5 - cx)
        M[1, 2] += (ch * 0.4 - cy)
        aligned = cv2.warpAffine(crop, M, (cw, ch), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        results.append((aligned, n_faces))
    return results


def _load_manifest(output_dir):
    """
    [BUG-SP1 fix] Only records with a TERMINAL status (see
    _TERMINAL_STATUSES_PREFIXES) go into the resume-skip set. Transient
    failures (read_error, verify_failed, save_error, batch_error) are
    intentionally left out so they get retried on the next run -- their
    original file was never deleted, so retrying costs nothing and
    silently skipping them forever would mean permanent, invisible data
    loss from a one-off glitch (disk hiccup, momentary I/O error, etc).
    """
    path = os.path.join(output_dir, MANIFEST_NAME)
    done = set()
    if os.path.isfile(path):
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    status = rec.get("status", "")
                    if status.startswith(_TERMINAL_STATUSES_PREFIXES):
                        done.add(rec["rel_path"])
                except Exception:
                    continue
    return done


def _append_manifest(output_dir, rel_path, status, dry_run):
    if dry_run:
        return  # [BUG FIX] a dry run must not affect resumability -- if
                 # it wrote manifest entries, a real run afterward would
                 # see everything already marked "done" and skip it,
                 # silently processing nothing.
    path = os.path.join(output_dir, MANIFEST_NAME)
    with open(path, "a") as f:
        f.write(json.dumps({"rel_path": rel_path, "status": status, "t": time.time()}) + "\n")


def _check_free_space(path, min_free_gb):
    free_gb = shutil.disk_usage(path).free / (1024 ** 3)
    if free_gb < min_free_gb:
        print(f"\nABORTING: only {free_gb:.2f} GB free at {path}, "
              f"below --min-free-gb {min_free_gb}. Stopping before writing "
              f"more data or deleting more originals so you don't end up "
              f"in a worse state than you started.")
        sys.exit(1)


def _scan_dataset(dataset_dir):
    """Yields (identity_name, rel_path, abs_path) for every image file."""
    for identity in sorted(os.listdir(dataset_dir)):
        idir = os.path.join(dataset_dir, identity)
        if not os.path.isdir(idir):
            continue
        for fname in sorted(os.listdir(idir)):
            if fname.lower().endswith(IMG_EXTS):
                rel = os.path.join(identity, fname)
                yield identity, rel, os.path.join(idir, fname)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True,
                     help="raw dataset root (per-identity subfolders of images)")
    ap.add_argument("--output-dir", required=True,
                     help="where processed/aligned crops get written "
                          "(same per-identity subfolder structure)")
    ap.add_argument("--batch-size", type=int, default=8,
                     help="images per model inference call (default 8 -- "
                          "conservative for 16GB RAM; raise if you have "
                          "headroom, lower if you see memory pressure)")
    ap.add_argument("--io-workers", type=int, default=4,
                     help="thread-pool size for disk read/decode/resize/save "
                          "around the one shared model session (default 4; "
                          "these are I/O threads, not extra model copies)")
    ap.add_argument("--max-side", type=int, default=384,
                     help="cap the saved crop's longest side in pixels "
                          "(default 384 -- plenty for this pipeline, since "
                          "place_on_camera_canvas() resizes again anyway; "
                          "shrinks output size substantially vs. full-res "
                          "VGGFace2/CASIA originals)")
    ap.add_argument("--jpeg-quality", type=int, default=90)
    ap.add_argument("--min-free-gb", type=float, default=2.0,
                     help="abort if free disk space drops below this "
                          "(default 2.0 -- safety margin on a tight-disk Mac)")
    ap.add_argument("--backend", choices=("yunet", "bisenet"), default="yunet",
                     help="face detect+align backend (default yunet -- "
                          "~1-3ms/image, CPU-only, no CoreML fragmentation; "
                          "'bisenet' is the original per-pixel segmentation "
                          "path, kept for A/B comparison. See "
                          "grumblefish_yunet_detect.py's module docstring "
                          "for the full diagnosis of why bisenet was slow.")
    ap.add_argument("--weights-path", default=None,
                     help="override the backend's default weights path "
                          "(defaults to seg_weights/yunet_2026may.onnx for "
                          "--backend yunet, seg_weights/resnet18.onnx for "
                          "--backend bisenet)")
    ap.add_argument("--dry-run", action="store_true",
                     help="process and report, but never delete originals "
                          "or write outputs -- use this first")
    ap.add_argument("--keep-originals", action="store_true",
                     help="process and save outputs, but never delete "
                          "originals (use if you have disk room to spare "
                          "and want to keep both)")
    ap.add_argument("--limit", type=int, default=None,
                     help="debug: stop after N images total")
    args = ap.parse_args()

    dataset_dir = os.path.expanduser(args.dataset)
    output_dir = os.path.expanduser(args.output_dir)
    if not os.path.isdir(dataset_dir):
        sys.exit(f"ERROR: dataset dir not found: {dataset_dir}")
    if os.path.abspath(dataset_dir) == os.path.abspath(output_dir):
        sys.exit("ERROR: --output-dir must be different from --dataset "
                  "(this script deletes originals from --dataset; writing "
                  "outputs into the same tree would be unrecoverable if "
                  "anything goes wrong).")

    os.makedirs(output_dir, exist_ok=True)

    weights_path = args.weights_path
    if weights_path is None:
        weights_path = (YUNET_DEFAULT_WEIGHTS_PATH if args.backend == "yunet"
                         else BISENET_DEFAULT_WEIGHTS_PATH)

    print("=" * 70)
    print("grumblefish_seg_preprocess.py")
    print(f"backend: {args.backend}   weights: {weights_path}")
    print("=" * 70)
    if args.dry_run:
        print("DRY RUN -- nothing will be written or deleted.")
    elif args.keep_originals:
        print("keep-originals set -- outputs will be written, originals kept.")
    else:
        print("!! LIVE RUN -- original files WILL be permanently deleted  !!")
        print("!! after each is successfully processed and verified.      !!")
        print("!! Make sure you have an independent backup of the raw     !!")
        print("!! dataset before continuing (external drive / re-download !!")
        print("!! archive). This script cannot undo deletions.            !!")
    print()

    # Load the model ONCE, in the main process, before touching any files.
    if args.backend == "bisenet":
        # intra_op_threads=1 because we're already parallelizing I/O with a
        # thread pool -- letting ORT also spread each call across all cores
        # would oversubscribe and fight the pool for the same cores.
        _get_session(weights_path, intra_op_threads=1)
    else:
        # YuNet uses OpenCV's own DNN backend (not onnxruntime) and each
        # call is ~1-3ms, so there's no equivalent intra-op contention
        # concern here -- just warm the singleton before the main loop.
        from grumblefish_yunet_detect import _get_detector
        _get_detector(weights_path)

    done = _load_manifest(output_dir)
    print(f"Resuming: {len(done)} images already recorded as done in "
          f"{os.path.join(output_dir, MANIFEST_NAME)}")

    work = []
    for identity, rel, abs_path in _scan_dataset(dataset_dir):
        if rel in done:
            continue
        out_path = os.path.join(output_dir, os.path.splitext(rel)[0] + ".jpg")
        if not os.path.isfile(abs_path) and os.path.isfile(out_path):
            # Original already gone (earlier interrupted run got past the
            # delete step but before the manifest write) and output
            # exists -- treat as done, don't reprocess or error.
            _append_manifest(output_dir, rel, "already_done", args.dry_run)
            continue
        if os.path.isfile(abs_path):
            work.append((identity, rel, abs_path, out_path))
        if args.limit and len(work) >= args.limit:
            break

    total = len(work)
    print(f"{total} images to process.")
    if total == 0:
        print("Nothing to do.")
        return

    n_ok = n_no_face = n_multi_face = n_read_err = n_verify_fail = n_batch_err = 0
    t0 = time.time()

    def _read_one(item):
        identity, rel, abs_path, out_path = item
        try:
            img = np.asarray(Image.open(abs_path).convert("RGB"), dtype=np.uint8)
            return item, img, None
        except Exception as e:
            return item, None, str(e)

    # Process in batches: read a batch's worth of images concurrently
    # (I/O-bound, thread pool), run ONE shared-model batched inference
    # call on them, then save+verify+delete each result. Peak extra disk
    # usage at any moment is roughly one batch of originals + one batch
    # of outputs, not the whole dataset twice.
    with ThreadPoolExecutor(max_workers=args.io_workers) as pool:
        i = 0
        while i < total:
            batch_items = work[i:i + args.batch_size]
            _check_free_space(output_dir, args.min_free_gb)

            read_results = list(pool.map(_read_one, batch_items))
            valid = [(item, img) for item, img, err in read_results if img is not None]
            for item, img, err in read_results:
                if img is None:
                    n_read_err += 1
                    print(f"  WARN: failed to read {item[2]}: {err}")
                    _append_manifest(output_dir, item[1], f"read_error:{err}", args.dry_run)

            if valid:
                batch_err_msg = None
                try:
                    raw_imgs = [img for _, img in valid]
                    seg_results = _batch_detect_and_align(raw_imgs, FACE_DETECT_MARGIN_FRAC,
                                                            backend=args.backend,
                                                            weights_path=weights_path)
                    batch_failed = False
                except Exception as e:
                    # [BUG-SP3 fix] Python deletes the `except ... as e`
                    # name at the end of this block, so `e` can't be
                    # referenced below (outside this except) without
                    # raising UnboundLocalError -- capture the message as
                    # a plain string here instead, while it's still valid.
                    batch_err_msg = str(e)
                    # A batch-level failure must not kill the whole run --
                    # log it, count every image in this batch as failed,
                    # and continue with the next batch.
                    #
                    # [BUG-SP2 fix] This used to set seg_results to
                    # [(None, 0)] * len(valid), which _save_one() then
                    # recorded as status "no_face" for every image in the
                    # batch -- indistinguishable from a real "no face
                    # detected" outcome. That's wrong twice over: it
                    # pollutes the no_face count with what's actually an
                    # infrastructure error, AND (combined with the
                    # BUG-SP1 manifest bug) would have permanently marked
                    # perfectly good photos as "no face" forever. Now
                    # tagged as its own "batch_error" status, which
                    # BUG-SP1's fix already keeps out of the terminal/done
                    # set, so these images are retried on the next run.
                    traceback.print_exc()
                    seg_results = None
                    batch_failed = True
                    print(f"  WARN: batch inference failed ({e}); "
                          f"skipping this batch of {len(valid)} images "
                          f"(will retry on next run)")

                if batch_failed:
                    for item, _img in valid:
                        rel = item[1]
                        n_batch_err += 1
                        _append_manifest(output_dir, rel, f"batch_error:{batch_err_msg}", args.dry_run)
                        print(f"  WARN: {rel}: batch_error")
                    i += args.batch_size
                    done_so_far = min(i, total)
                    elapsed = time.time() - t0
                    rate = done_so_far / elapsed if elapsed > 0 else 0
                    eta_min = (total - done_so_far) / rate / 60 if rate > 0 else float("nan")
                    print(f"  {done_so_far}/{total}  ok={n_ok} no_face={n_no_face} "
                          f"multi_face={n_multi_face} read_err={n_read_err} "
                          f"verify_fail={n_verify_fail} batch_err={n_batch_err}  "
                          f"[{elapsed:.0f}s elapsed, ~{eta_min:.0f}m remaining]")
                    continue

                def _save_one(args_tuple):
                    (identity, rel, abs_path, out_path), (crop, n_faces) = args_tuple
                    if crop is None:
                        return rel, "no_face" if n_faces == 0 else f"multi_face_{n_faces}"
                    try:
                        if not args.dry_run:
                            _save_compact(crop, out_path, args.max_side, args.jpeg_quality)
                            if not _verify_saved(out_path):
                                return rel, "verify_failed"
                            if not args.keep_originals:
                                os.remove(abs_path)
                        return rel, "ok"
                    except Exception as e:
                        return rel, f"save_error:{e}"

                for (item, _), seg_res in zip(valid, seg_results):
                    rel, status = _save_one((item, seg_res))
                    _append_manifest(output_dir, rel, status, args.dry_run)
                    if status == "ok":
                        n_ok += 1
                    elif status == "no_face":
                        n_no_face += 1
                    elif status.startswith("multi_face"):
                        n_multi_face += 1
                    elif status == "verify_failed":
                        n_verify_fail += 1
                        print(f"  WARN: verify failed for {rel}, original KEPT")
                    else:
                        print(f"  WARN: {rel}: {status}")

            i += args.batch_size
            done_so_far = min(i, total)
            elapsed = time.time() - t0
            rate = done_so_far / elapsed if elapsed > 0 else 0
            eta_min = (total - done_so_far) / rate / 60 if rate > 0 else float("nan")
            print(f"  {done_so_far}/{total}  ok={n_ok} no_face={n_no_face} "
                  f"multi_face={n_multi_face} read_err={n_read_err} "
                  f"verify_fail={n_verify_fail} batch_err={n_batch_err}  "
                  f"[{elapsed:.0f}s elapsed, ~{eta_min:.0f}m remaining]")

    print()
    print("Done.")
    print(f"  ok:            {n_ok}")
    print(f"  no_face:       {n_no_face}")
    print(f"  multi_face:    {n_multi_face}")
    print(f"  read_error:    {n_read_err}  (retried automatically next run)")
    print(f"  verify_failed: {n_verify_fail}  (originals kept, retried automatically next run)")
    print(f"  batch_error:   {n_batch_err}  (originals kept, retried automatically next run)")
    if not args.dry_run:
        print(f"\nNext step:")
        print(f"  python3 grumblefish_train_model.py --dataset {output_dir} "
              f"--face-detect-method pre-cropped")


if __name__ == "__main__":
    main()
