"""
grumblefish_fit_skin_calibration.py
====================================
Closes the Stage 1 "real calibration data" blocker: fits the 3-D
Mahalanobis skin ellipse (Cb, Cr, S) used by
grumblefish_extract_features.py's skin gate to REAL skin pixels sampled
from tone-diverse face datasets, instead of shipping forever on
FALLBACK_PARAMS (an ellipse derived by algebra from the old v2
rectangular Cb/Cr box — not fit to any actual pixels).

WHY THESE THREE DATASETS
------------------------
FairFace, UTKFace, and RFW (Racial Faces in the Wild) were chosen
specifically because each has explicit race/ethnicity labels or
near-even coverage across skin tones. Sampling skin pixels from ONLY
lighter- or ONLY darker-skinned faces would bias MAHA_THRESH_SQ toward
that subset (this is exactly the kind of dataset-composition bug that
made the old FALLBACK_PARAMS untrustworthy for anyone outside the
narrow tone range the original v2 rectangular box was tuned on). This
script draws an EQUAL image budget from each dataset root you supply,
so no single dataset dominates the fitted ellipse.

HOW SKIN PIXELS ARE LABELED
----------------------------
Naive approaches (center-face box, hand-drawn oval) leak non-skin
pixels (eyes, brows, mouth, hair) into the sample, which is exactly the
kind of contamination that makes a fitted ellipse worse than a careful
hand-tuned one. Instead this script reuses the BiSeNet face-parser
already wired up in grumblefish_build_face_prior.py: CelebAMask-HQ class
1 is literally "skin" (excludes eyes/brows/lips/hair/ears by
construction), so every sampled pixel is a true skin pixel, across
whatever pose/lighting/tone that face happens to have.

MEMORY / DISK BUDGET (25GB free / 16GB RAM Mac)
-------------------------------------------------
- Only one decoded image is held in memory at a time (same streaming
  pattern as grumblefish_build_face_prior.py).
- At most SAMPLES_PER_IMAGE skin pixels are kept per image (random
  subsample, not all of them) — an image can have 20k+ skin pixels;
  keeping all of them from thousands of images would blow past 16GB.
  With the defaults (300 px/image x up to ~6000 images) the accumulated
  sample array tops out at ~7.2M floats x 3 channels x 4 bytes ≈ 86MB —
  trivial.
- --delete-after removes each source image immediately after its skin
  pixels are sampled, same as grumblefish_build_face_prior.py, so this
  can run directly against a freshly-downloaded, not-yet-trimmed copy
  of any of these datasets without needing 2x the disk space.

USAGE
-----
    python3 grumblefish_fit_skin_calibration.py \\
        --fairface-dir  ~/Downloads/fairface/train \\
        --utkface-dir   ~/Downloads/UTKFace \\
        --rfw-dir       ~/Downloads/RFW/data \\
        --images-per-dataset 2000

    # Tight on disk? delete sources as you go:
    python3 grumblefish_fit_skin_calibration.py \\
        --fairface-dir ~/Downloads/fairface/train \\
        --delete-after

You do NOT need all three flags — pass whichever dataset roots you
actually have locally; the script fits from however many you provide
(at least one required). This script does not download anything itself
(no network in most sandboxes, and these datasets require accepting
each one's own license/access terms) — point it at a copy you already
have on disk.

OUTPUT
------
    grumblefish_skin_params_calibrated.json

Drop this next to grumblefish_extract_features.py (same folder). It is
picked up automatically on the next run — DEFAULT_SKIN_PARAMS
(see BUG-EF6 in that file) prefers this file over FALLBACK_PARAMS with
no other code changes needed. Re-run grumblefish_train_model.py
afterward so the exported weights reflect the real skin gate.
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grumblefish_extract_features as ext
from grumblefish_build_face_prior import load_parser, _get_providers

SKIN_CLASS = 1  # CelebAMask-HQ: 1 = skin (excludes eyes/brows/lips/hair/ears)
SAMPLES_PER_IMAGE = 300   # random skin pixels kept per image (memory bound)
CROP_SIZE = 160           # resize target before parsing (matches ext.CROP_SIZE)

IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png")


def collect_paths(root: str, budget: int, rng: np.random.Generator) -> list:
    """
    Recursively collect image paths under `root`, shuffle with a fixed
    seed (avoids the lexicographic/identity-order bias BUG-BFP3 fixed
    for the face-prior script — same failure mode applies here), then
    cap at `budget` images.
    """
    paths = []
    for ext_glob in IMAGE_EXTS:
        paths += glob.glob(os.path.join(root, "**", ext_glob), recursive=True)
    if not paths:
        print(f"  WARNING: no images found under {root!r} — skipping this root.")
        return []
    rng.shuffle(paths)
    return paths[:budget]


def sample_skin_pixels_from_image(parser, path: str,
                                   samples_per_image: int,
                                   rng: np.random.Generator):
    """
    Load one image, run BiSeNet, keep only class==1 ("skin") pixels,
    convert to (Cb, Cr, S) via the SAME to_ycbcrs() the firmware/training
    pipeline uses (critical: fitting on a different color transform than
    what's actually applied at inference would silently miscalibrate the
    ellipse), and return up to `samples_per_image` random rows of shape
    (n, 3). Returns None if the image is unreadable or has no skin
    pixels detected.
    """
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return None
    if img_bgr.shape[:2] != (CROP_SIZE, CROP_SIZE):
        img_bgr = cv2.resize(img_bgr, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)

    label_map = parser.parse(img_bgr)
    skin_mask = label_map == SKIN_CLASS
    n_skin = int(skin_mask.sum())
    if n_skin < 50:  # too few real skin pixels to trust (profile view, occlusion, etc.)
        return None

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    _, Cb, Cr, S = ext.to_ycbcrs(img_rgb)

    rows, cols = np.where(skin_mask)
    if n_skin > samples_per_image:
        pick = rng.choice(n_skin, size=samples_per_image, replace=False)
        rows, cols = rows[pick], cols[pick]

    return np.stack([Cb[rows, cols], Cr[rows, cols], S[rows, cols]], axis=1).astype(np.float32)


def run_calibration(dataset_roots: dict, images_per_dataset: int,
                     delete_after: bool, seed: int = 0):
    """
    dataset_roots : {name: path} for whichever of fairface/utkface/rfw
                     were supplied (equal image budget each, see module
                     docstring on why equal budget matters for tone
                     balance).
    """
    rng = np.random.default_rng(seed)

    all_paths = []  # list of (name, path) so progress logging can say which dataset
    for name, root in dataset_roots.items():
        root = os.path.expanduser(root)
        if not os.path.isdir(root):
            sys.exit(f"ERROR: --{name}-dir path does not exist: {root!r}")
        paths = collect_paths(root, images_per_dataset, rng)
        print(f"[{name}] {len(paths)} images selected from {root}")
        all_paths += [(name, p) for p in paths]

    if not all_paths:
        sys.exit("ERROR: no images found across any supplied dataset root.")

    rng.shuffle(all_paths)  # interleave datasets so progress/ETA isn't dataset-serial

    if delete_after:
        print("  WARNING: source images will be permanently deleted after processing.")
        confirm = input("  Type 'yes' to continue: ").strip().lower()
        if confirm != "yes":
            sys.exit("Aborted.")

    print(f"[parser] Execution providers: {_get_providers()}")
    parser = load_parser(verbose=True)

    sample_chunks = []
    used = 0
    skipped = 0
    per_dataset_count = {name: 0 for name in dataset_roots}
    t_start = time.perf_counter()

    for i, (name, path) in enumerate(all_paths):
        chunk = sample_skin_pixels_from_image(parser, path, SAMPLES_PER_IMAGE, rng)
        if chunk is None:
            skipped += 1
        else:
            sample_chunks.append(chunk)
            used += 1
            per_dataset_count[name] += 1

        if delete_after:
            try:
                os.remove(path)
            except OSError as e:
                print(f"  WARN: could not delete {path}: {e}")

        if (i + 1) % 100 == 0 or (i + 1) == len(all_paths):
            elapsed = time.perf_counter() - t_start
            rate = (i + 1) / elapsed
            remaining = (len(all_paths) - i - 1) / max(rate, 1e-6)
            print(f"  {i+1}/{len(all_paths)}  used={used}  skipped={skipped}  "
                  f"elapsed={elapsed:.0f}s  ETA={remaining:.0f}s  ({rate:.1f} img/s)")

    if not sample_chunks:
        sys.exit("ERROR: no image yielded a usable skin mask (n_skin >= 50). "
                  "Check that the dataset roots actually contain face crops.")

    samples = np.concatenate(sample_chunks, axis=0)
    print(f"\nCollected {samples.shape[0]} skin-pixel samples from {used} images "
          f"({skipped} images skipped — no face/insufficient skin pixels detected).")
    print("Per-dataset image counts used:", per_dataset_count)

    params = ext.fit_skin_ellipse(samples)
    params["source"] = (
        f"fit_skin_ellipse on {samples.shape[0]} real skin-pixel samples from "
        f"{used} images across {list(dataset_roots.keys())} "
        f"(per-dataset budget={images_per_dataset}, seed={seed})"
    )
    return params, samples


def print_comparison(new_params: dict):
    """Print old (fallback) vs new (fitted) ellipse side by side."""
    old = ext.FALLBACK_PARAMS
    print("\n" + "=" * 60)
    print("FALLBACK (old, algebra-derived)  vs  CALIBRATED (new, real data)")
    print("=" * 60)
    print(f"  cb_mean:  {old['cb_mean']:.2f}  ->  {new_params['cb_mean']:.2f}")
    print(f"  cr_mean:  {old['cr_mean']:.2f}  ->  {new_params['cr_mean']:.2f}")
    print(f"  s_mean:   {old['s_mean']:.2f}  ->  {new_params['s_mean']:.2f}")


def main():
    ap = argparse.ArgumentParser(
        description="Fit the real Mahalanobis skin ellipse from FairFace/UTKFace/RFW "
                     "skin pixels (BiSeNet-labeled) — closes the Stage 1 calibration blocker."
    )
    ap.add_argument("--fairface-dir", default=None, help="Path to a local FairFace image root")
    ap.add_argument("--utkface-dir", default=None, help="Path to a local UTKFace image root")
    ap.add_argument("--rfw-dir", default=None, help="Path to a local RFW (Racial Faces in the Wild) image root")
    ap.add_argument("--images-per-dataset", type=int, default=2000,
                     help="Equal image budget drawn from EACH supplied dataset root "
                          "(default: 2000 — keeps tone representation balanced; see "
                          "module docstring for why equal budget matters)")
    ap.add_argument("--out-json", default="grumblefish_skin_params_calibrated.json",
                     help="Output path (default: grumblefish_skin_params_calibrated.json — "
                          "drop next to grumblefish_extract_features.py to auto-activate)")
    ap.add_argument("--delete-after", action="store_true",
                     help="Delete each source image immediately after its skin pixels are "
                          "sampled. Requires interactive confirmation. Cannot be undone.")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dataset_roots = {}
    if args.fairface_dir:
        dataset_roots["fairface"] = args.fairface_dir
    if args.utkface_dir:
        dataset_roots["utkface"] = args.utkface_dir
    if args.rfw_dir:
        dataset_roots["rfw"] = args.rfw_dir

    if not dataset_roots:
        sys.exit("ERROR: supply at least one of --fairface-dir / --utkface-dir / --rfw-dir "
                  "(point at a local copy you already have — this script does not download "
                  "datasets).")

    params, samples = run_calibration(dataset_roots, args.images_per_dataset,
                                       args.delete_after, args.seed)
    ext.save_skin_params(params, args.out_json)
    print_comparison(params)

    print(f"\nSaved: {args.out_json}")
    print(f"Drop it next to grumblefish_extract_features.py — it auto-activates on the "
          f"next import (DEFAULT_SKIN_PARAMS, see BUG-EF6). No other code changes needed.")
    print("Next step: re-run grumblefish_train_model.py so the exported weights reflect "
          "the real skin gate.")


if __name__ == "__main__":
    main()
