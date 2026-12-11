"""
grumblefish_analyze_thresholds.py
==========================================
Loads the embedding cache saved by grumblefish_train_model.py
(grumblefish_embed_cache.npz) and prints the FULL FAR/FRR
tradeoff table across thresholds/margins, instead of just the single
auto-picked (threshold, margin) that minimizes FRR subject to the FAR
ceiling.

[BUG 8 fix] This script previously simulated a DIFFERENT matching scheme
than either the firmware or grumblefish_train_model.py's own sweep: a
nearest-neighbor lookup against every train embedding as an 18-frame
gallery (compute_best_scores() below, old version). That's the OTHER
firmware lineage's scheme (saturated_esp32.ino), not what
ESP32_FaceRec_v2_12.ino actually does (single centroid per enrolled
identity, see handle_enroll_finalize()/identify()), AND it matched
against every training identity rather than a realistic deployment-size
gallery -- the same two bugs BUG 2 and BUG 4 fixed in the training
script's own sweep_threshold_margin(), just re-introduced here because
this file duplicated the logic instead of importing it. Fixed by
importing grumblefish_train_model directly and reusing
simulate_enrollment() / the same gallery-subsampling scheme, so this
script and the training script's auto-picked threshold can never
silently diverge again.

BUG-AT1 fix: OUT_DIR was a second hardcoded copy of the output path,
pointing at the OLD esp32_saturation_v2 folder from the other firmware
lineage instead of grumblefish_train_model.py's actual OUT_DIR. Fixed:
CACHE_PATH now derives from tm.OUT_DIR directly, so this script always
looks in the same place grumblefish_train_model.py actually wrote the
cache, with no second path to keep in sync by hand.

Why this script still matters even with sweep_threshold_margin() fixed:
the training script's auto-pick optimizes for FRR subject to a single
FAR ceiling, which may not match what you actually want. For a
door-lock use case, a high FRR (locks out real people constantly) is
often much worse in practice than a slightly higher FAR -- but the
auto-pick has no way to know that trade-off matters more to you. This
script shows the whole curve so you can choose the point yourself.

Run (fast -- no feature extraction, no PCA/LDA, just loads the cache):
    python3 grumblefish_analyze_thresholds.py
    python3 grumblefish_analyze_thresholds.py --max-far 0.10
    python3 grumblefish_analyze_thresholds.py --gallery-size 80
"""

import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import grumblefish_train_model as tm

# [BUG-AT1 fix] This used to hardcode its own copy of OUT_DIR
# ("esp32_saturation_v2" — a stale path from the OTHER firmware lineage,
# see BUG 3 in grumblefish_train_model.py's docstring), separate from
# grumblefish_train_model.py's OUT_DIR ("grumblefish_facerec_bundle/.../output").
# That's the exact duplication failure mode BUG 8's fix docstring above
# already warned about for compute_best_scores() -- two copies of the
# same path that can silently drift apart. Fixed: import tm.OUT_DIR
# directly so the cache path can never diverge from where
# grumblefish_train_model.py actually writes grumblefish_embed_cache.npz.
CACHE_PATH = os.path.join(tm.OUT_DIR, "grumblefish_embed_cache.npz")


def compute_best_scores(train_emb, y_train, val_emb, y_val,
                         gallery_size, gallery_draws, n_bootstrap, rng):
    """
    [BUG 8 fix] Real scheme: for each of gallery_draws random
    deployment-size identity subsets, simulate single-centroid
    enrollment (tm.simulate_enrollment, matching handle_enroll_finalize()
    exactly) for n_bootstrap independent frame draws, then score ALL val
    frames against just that gallery -- same logic as
    tm.sweep_threshold_margin(), pulled out here so this script can
    report the full curve instead of just tm's single auto-picked point.

    Returns best_score, margin, genuine (all pooled across every
    gallery_draws x n_bootstrap simulation, length gallery_draws *
    n_bootstrap * len(val_emb)).
    """
    train_emb = train_emb.astype(np.float32, copy=False)
    val_emb = val_emb.astype(np.float32, copy=False)
    ids_all = np.unique(y_train)

    order = np.argsort(y_train, kind="stable")
    sorted_labels = y_train[order]
    sorted_emb = train_emb[order]
    boundaries = np.searchsorted(sorted_labels, ids_all)
    boundaries = np.append(boundaries, len(sorted_labels))
    id_to_k = {identity: k for k, identity in enumerate(ids_all)}

    enrollable = np.array([
        (boundaries[k + 1] - boundaries[k]) >= tm.MIN_VALID_FRAMES
        for k in range(len(ids_all))
    ])
    enrollable_ids = ids_all[enrollable]
    effective_gallery_size = min(gallery_size, len(enrollable_ids))
    if effective_gallery_size < gallery_size:
        print(f"  NOTE: only {len(enrollable_ids)} identities have >= "
              f"{tm.MIN_VALID_FRAMES} train frames -> using gallery_size="
              f"{effective_gallery_size} instead of {gallery_size}.")

    all_best_score, all_margin, all_genuine = [], [], []

    for gdraw in range(gallery_draws):
        gallery_ids = rng.choice(enrollable_ids, size=effective_gallery_size,
                                  replace=False)
        gallery_ids_sorted = np.sort(gallery_ids)
        gallery_ks = [id_to_k[i] for i in gallery_ids_sorted]
        in_gallery_val = np.isin(y_val, gallery_ids_sorted)

        for draw in range(n_bootstrap):
            centroids = np.zeros((len(gallery_ks), train_emb.shape[1]), dtype=np.float32)
            centroid_valid = np.zeros(len(gallery_ks), dtype=bool)
            for j, k in enumerate(gallery_ks):
                start, end = boundaries[k], boundaries[k + 1]
                id_block = sorted_emb[start:end]
                c = tm.simulate_enrollment(id_block, rng)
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
            genuine = in_gallery_val & (gallery_ids_sorted[best_idx] == y_val)

            all_best_score.append(best_score)
            all_margin.append(margin)
            all_genuine.append(genuine)

    if not all_best_score:
        print("ERROR: no gallery draw could simulate a valid enrollment. "
              "Check MIN_VALID_FRAMES against your dataset's per-identity "
              "train frame counts.")
        sys.exit(1)

    return (np.concatenate(all_best_score),
            np.concatenate(all_margin),
            np.concatenate(all_genuine))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=CACHE_PATH)
    ap.add_argument("--max-far", type=float, default=None,
                     help="Only show rows with FAR <= this fraction (e.g. 0.10 for 10%%)")
    ap.add_argument("--top", type=int, default=20,
                     help="How many rows to print, sorted by best FRR first")
    ap.add_argument("--gallery-size", type=int, default=tm.DEPLOY_GALLERY_SIZE,
                     help=f"Simulated deployment gallery size (default: "
                          f"{tm.DEPLOY_GALLERY_SIZE}, matching grumblefish_train_model.py's "
                          f"DEPLOY_GALLERY_SIZE -- keep these in sync)")
    ap.add_argument("--gallery-draws", type=int, default=tm.GALLERY_DRAWS,
                     help="independent random gallery subsets to average over")
    ap.add_argument("--bootstrap", type=int, default=tm.ENROLL_BOOTSTRAP_DRAWS,
                     help="independent enrollment-frame draws per gallery")
    ap.add_argument("--seed", type=int, default=tm.RNG_SEED)
    args = ap.parse_args()

    if not os.path.isfile(args.cache):
        print(f"ERROR: cache file not found at {args.cache}")
        print("Run grumblefish_train_model.py first to generate it.")
        return

    data = np.load(args.cache)
    train_emb, val_emb = data["train_emb"], data["val_emb"]
    y_train, y_val = data["y_train"], data["y_val"]
    print(f"Loaded cache: {train_emb.shape[0]} train / {val_emb.shape[0]} val embeddings, "
          f"{len(np.unique(y_train))} identities")
    print(f"Simulating deployment gallery_size={args.gallery_size}, "
          f"gallery_draws={args.gallery_draws}, bootstrap={args.bootstrap} "
          f"(matches grumblefish_train_model.py's sweep_threshold_margin scheme)")
    print()

    rng = np.random.default_rng(args.seed)
    best_score, margin, genuine = compute_best_scores(
        train_emb, y_train, val_emb, y_val,
        args.gallery_size, args.gallery_draws, args.bootstrap, rng)

    thresholds = np.linspace(0.05, 0.95, 37)
    margins = np.linspace(0.0, 0.30, 16)

    rows = []
    for th in thresholds:
        for mg in margins:
            accept = (best_score >= th) & (margin >= mg)
            frr = 1.0 - (accept & genuine).sum() / max(1, genuine.sum())
            far = (accept & ~genuine).sum() / max(1, (~genuine).sum())
            rows.append((th, mg, far, frr))

    if args.max_far is not None:
        rows = [r for r in rows if r[2] <= args.max_far]
        if not rows:
            print(f"No (threshold, margin) combos found with FAR <= {args.max_far*100:.1f}%. "
                  f"Try a higher --max-far.")
            return

    rows.sort(key=lambda r: r[3])  # sort by FRR ascending -- best usability first

    print(f"{'Threshold':>10} {'Margin':>8} {'FAR %':>8} {'FRR %':>8}")
    print("-" * 38)
    for th, mg, far, frr in rows[:args.top]:
        print(f"{th:>10.3f} {mg:>8.3f} {far*100:>8.2f} {frr*100:>8.2f}")

    print()
    print("Lower FRR = fewer real people locked out. Lower FAR = fewer false accepts.")
    print("Pick the row that fits your priorities, then manually set RECOG_THRESHOLD")
    print("and MIN_MARGIN in grumblefish_face_lda_weights_v12.h to match (or re-export via")
    print("the training script's export_files() using these values).")


if __name__ == "__main__":
    main()
