"""
grumblefish_build_face_prior.py
================================
Builds a data-driven face-prior mask from real face-parsing segmentation
using BiSeNet (ResNet18, CelebAMask-HQ, 19 classes), then optionally
deletes each source image after processing to keep disk use bounded.

WHY THIS EXISTS
---------------
FACE_PRIOR is a fixed 160×160 binary mask baked in once offline and
exported as packed bits into the firmware header (ext.pack_prior_bits →
grumblefish_train_model.py → face_prior_bits[] in the .h file). So
swapping "hand-drawn ellipse" for "empirically-measured face region
averaged over hundreds of real aligned faces" costs zero new runtime
on the ESP32.

MODEL
-----
BiSeNet (ResNet18 backbone) fine-tuned on CelebAMask-HQ, 19 semantic
classes, via the `uniface` package (MIT license):

    pip install uniface onnxruntime

CelebAMask-HQ label indices:
  0 background   1 skin        2 l_brow   3 r_brow    4 l_eye
  5 r_eye        6 eye_g       7 l_ear    8 r_ear      9 ear_r
  10 nose        11 mouth      12 u_lip   13 l_lip     14 neck
  15 neck_l      16 cloth      17 hair    18 hat

APPLE SILICON ACCELERATION
---------------------------
onnxruntime on arm64 macOS ships with CoreMLExecutionProvider.
This script explicitly requests providers in priority order:
  CoreMLExecutionProvider → ANE / GPU (Core ML picks per-op)
  CPUExecutionProvider    → fallback (Accelerate BLAS, still fast)

No manual override needed. Run `python3 -c "from uniface.parsing import
BiSeNet; from uniface.constants import ParsingWeights; m=BiSeNet(model_name
=ParsingWeights.RESNET18); print(m.session.get_providers())"` to confirm
CoreMLExecutionProvider appears first.

USAGE
-----
    python3 grumblefish_build_face_prior.py \\
        --crops-dir /path/to/aligned_160x160_crops \\
        --n-samples 500

    # Delete source images after processing to save space (~25GB free):
    python3 grumblefish_build_face_prior.py \\
        --crops-dir /path/to/aligned_160x160_crops \\
        --n-samples 500 \\
        --delete-after

CHANGES vs PREVIOUS VERSION
-----------------------------
BUG-BFP1  Parser was loaded before the image list was checked — so the
          50MB model download/init happened even if --crops-dir was empty
          or pointed at a non-existent path. Fixed: check paths first.

BUG-BFP2  No --delete-after option. Added: each source image is removed
          immediately after its mask is computed, so at most one decoded
          image (≤ ~0.3MB at 160×160 RGB) is in memory at once. The
          original source is gone before the next image is loaded.

BUG-BFP3  glob results were sorted() which on macOS gives lexicographic
          order correlated with person ID — random sampling was therefore
          biased toward earlier identities. Fixed: shuffle before sampling.

OPT-1   Explicit CoreML provider list passed to BiSeNet so the ANE/GPU
        path is used immediately rather than relying on uniface's
        auto-detection (which works, but spelling it out makes it auditable
        and avoids any version-specific auto-detect behaviour).

OPT-2   float32 accumulator instead of float64 — halves accumulation
        memory (160×160×4B = 100KB vs 200KB), negligible precision loss
        for a probability average.

OPT-3   Progress logging now shows elapsed time and estimated remaining.

OUTPUT
------
  grumblefish_face_prior_learned.npy   -- (160,160) uint8, 1=face region
  grumblefish_face_prior_heatmap.png   -- mean probability map for visual
                                          sanity check

grumblefish_extract_features.py's make_face_prior() picks up the .npy
automatically if it exists next to it; falls back to geometric otherwise.
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import cv2

CROP_SIZE = 160  # must match ext.CROP_SIZE

# Classes considered part of "the face" for recognition purposes.
# Excluded: hair(17), hat(18), cloth(16), neck(14), neck_l(15),
# background(0), eye_g(6) — all are nuisance variables.
FACE_CLASSES = {1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13}

DEFAULT_THRESH = 0.5   # a pixel is "face" if ≥50% of sampled images say so


def _get_providers():
    """
    Return an onnxruntime provider list that prefers Apple Silicon
    CoreML (ANE/GPU) before falling back to CPU Accelerate.
    """
    try:
        import onnxruntime as ort
        available = [p for p in ort.get_available_providers()]
    except Exception:
        available = []

    preferred = []
    if "CoreMLExecutionProvider" in available:
        preferred.append("CoreMLExecutionProvider")
    preferred.append("CPUExecutionProvider")
    return preferred


def load_parser(verbose: bool = True):
    """
    Load BiSeNet with the best available provider (CoreML → CPU).
    Exits with a helpful message if uniface/onnxruntime isn't installed.
    """
    try:
        from uniface.parsing import BiSeNet
        from uniface.constants import ParsingWeights
    except ImportError:
        sys.exit(
            "Missing dependency. In your venv:\n"
            "    pip install uniface onnxruntime\n"
            "(add --break-system-packages if you're outside a venv)"
        )
    providers = _get_providers()
    if verbose:
        print(f"[parser] Execution providers: {providers}")
    # OPT-1: explicit provider list
    model = BiSeNet(model_name=ParsingWeights.RESNET18, providers=providers)
    if verbose and "CoreMLExecutionProvider" in providers:
        active = model.session.get_providers()
        print(f"[parser] Active providers (confirmed by ONNX session): {active}")
    return model


def face_region_mask(parser, bgr_img: np.ndarray) -> np.ndarray:
    """Run BiSeNet; return boolean (H,W) 'is face region' mask."""
    label_map = parser.parse(bgr_img)
    return np.isin(label_map, list(FACE_CLASSES))


def collect_paths(crops_dir: str) -> list:
    """
    Collect image paths recursively. [BUG-BFP3 fix]: shuffle with a
    fixed seed so sampling is not biased by lexicographic folder order.
    """
    paths = (
        glob.glob(os.path.join(crops_dir, "**", "*.jpg"),  recursive=True) +
        glob.glob(os.path.join(crops_dir, "**", "*.jpeg"), recursive=True) +
        glob.glob(os.path.join(crops_dir, "**", "*.png"),  recursive=True)
    )
    if not paths:
        sys.exit(f"No images found under {crops_dir!r}")
    rng = np.random.default_rng(0)
    rng.shuffle(paths)   # shuffle in-place for reproducible but unbiased order
    return paths


def build_prior(crops_dir: str, n_samples: int, threshold: float,
                delete_after: bool = False):
    """
    Run BiSeNet on up to n_samples images and compute the average
    face-region mask.

    [BUG-BFP1 fix]: paths are collected and validated BEFORE loading the
    parser model (avoids a 50MB model init just to hit a path error).

    [BUG-BFP2 / delete_after]: if delete_after=True, each source image is
    removed immediately after segmentation. At any point only one decoded
    image is in memory — the prior accumulator is ≤100KB (float32 160×160).
    """
    paths = collect_paths(crops_dir)
    if len(paths) > n_samples:
        paths = list(paths[:n_samples])  # already shuffled, just take first N
    print(f"Building face prior from {len(paths)} images "
          f"(delete_after={delete_after})...")
    if delete_after:
        print("  WARNING: source images will be permanently deleted after processing.")
        confirm = input("  Type 'yes' to continue: ").strip().lower()
        if confirm != "yes":
            sys.exit("Aborted.")

    # [BUG-BFP1 fix]: load parser AFTER path validation
    parser = load_parser()

    # OPT-2: float32 accumulator (halves memory vs float64)
    accum = np.zeros((CROP_SIZE, CROP_SIZE), dtype=np.float32)
    used = 0
    t_start = time.perf_counter()

    for i, p in enumerate(paths):
        img = cv2.imread(p, cv2.IMREAD_COLOR)
        if img is None:
            print(f"  WARN: could not read {p} — skipping")
            # Still delete if requested (corrupt/unreadable file, no use keeping it)
            if delete_after:
                try:
                    os.remove(p)
                except OSError:
                    pass
            continue
        if img.shape[:2] != (CROP_SIZE, CROP_SIZE):
            img = cv2.resize(img, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)
        mask = face_region_mask(parser, img)
        accum += mask.astype(np.float32)
        used += 1

        # [BUG-BFP2]: delete the source image immediately after processing
        if delete_after:
            try:
                os.remove(p)
            except OSError as e:
                print(f"  WARN: could not delete {p}: {e}")

        # OPT-3: progress with elapsed/ETA
        if (i + 1) % 50 == 0 or (i + 1) == len(paths):
            elapsed = time.perf_counter() - t_start
            rate = (i + 1) / elapsed
            remaining = (len(paths) - i - 1) / max(rate, 1e-6)
            print(f"  {i+1}/{len(paths)}  "
                  f"elapsed={elapsed:.0f}s  "
                  f"ETA={remaining:.0f}s  "
                  f"({rate:.1f} img/s)")

    if used == 0:
        sys.exit("No images could be read/parsed.")

    prob_map = accum / used
    binary_prior = (prob_map >= threshold).astype(np.uint8)

    coverage = binary_prior.mean() * 100
    print(f"Used {used} images. Learned-prior coverage: {coverage:.1f}% of pixels "
          f"(geometric ellipse baseline ≈39%).")
    return prob_map, binary_prior


def save_heatmap(prob_map: np.ndarray, out_path: str):
    heat = (prob_map * 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    cv2.imwrite(out_path, heat_color)


def main():
    ap = argparse.ArgumentParser(
        description="Build a data-driven face-prior mask via BiSeNet segmentation."
    )
    ap.add_argument("--crops-dir", required=True,
                    help="Directory of aligned 160×160 face crops "
                         "(scanned recursively for .jpg/.jpeg/.png)")
    ap.add_argument("--n-samples", type=int, default=500,
                    help="Max images to process (default: 500; already-shuffled "
                         "so sampling is unbiased across identities)")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESH,
                    help="Fraction of images that must label a pixel as face "
                         "for it to be included in the prior (default: 0.5)")
    ap.add_argument("--out-npy",
                    default="grumblefish_face_prior_learned.npy",
                    help="Output .npy path (default: grumblefish_face_prior_learned.npy)")
    ap.add_argument("--out-heatmap",
                    default="grumblefish_face_prior_heatmap.png",
                    help="Output heatmap .png path for visual inspection")
    ap.add_argument("--delete-after", action="store_true",
                    help="[BUG-BFP2 fix] Delete each source image immediately "
                         "after its mask is computed. Useful when disk space is "
                         "tight (~25GB free). Requires interactive confirmation "
                         "before starting. Cannot be undone.")
    args = ap.parse_args()

    prob_map, binary_prior = build_prior(
        args.crops_dir, args.n_samples, args.threshold, args.delete_after
    )
    np.save(args.out_npy, binary_prior)
    save_heatmap(prob_map, args.out_heatmap)

    print(f"\nSaved:\n  {args.out_npy}  (drop this next to "
          f"grumblefish_extract_features.py)\n  {args.out_heatmap}  "
          f"(visual sanity check — open before retraining)")
    print("\nNext step: re-run grumblefish_train_model.py — it will pick up "
          "the new ext.FACE_PRIOR automatically.")


if __name__ == "__main__":
    main()
