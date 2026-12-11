#!/usr/bin/env python3
"""
plot_genuine_impostor_similarity.py

Loads grumblefish_embed_cache.npz and plots genuine (same-identity) vs.
impostor (different-identity) cosine similarity distributions.

This tells you whether low recognition accuracy (high FRR) is a:
  - THRESHOLD problem: distributions are separable but the operating point
    is in the wrong place -> re-sweep RECOG_THRESHOLD / MIN_MARGIN.
  - DISCRIMINABILITY problem: distributions overlap heavily -> no threshold
    fixes this, the embedding itself (PCA/LDA fit) needs to change.

Usage:
    python3 plot_genuine_impostor_similarity.py --cache output/grumblefish_embed_cache.npz
"""

import argparse
import sys
import numpy as np
import matplotlib.pyplot as plt


def load_cache(path):
    data = np.load(path, allow_pickle=True)
    print(f"Keys found in {path}: {list(data.keys())}")
    for k in data.keys():
        try:
            print(f"  {k}: shape={data[k].shape} dtype={data[k].dtype}")
        except AttributeError:
            print(f"  {k}: {type(data[k])}")
    return data


def guess_fields(data):
    """
    Try to find the embeddings array and the identity-label array under
    common naming conventions. Adjust the candidate lists below if your
    actual key names differ (the printout from load_cache will tell you).
    """
    keys = list(data.keys())

    embed_candidates = ["embeddings", "embeds", "features", "X", "val_embeddings", "embed"]
    label_candidates = ["labels", "identities", "y", "ids", "identity_ids", "val_labels"]

    embed_key = next((k for k in embed_candidates if k in keys), None)
    label_key = next((k for k in label_candidates if k in keys), None)

    if embed_key is None or label_key is None:
        print("\nCould not auto-detect embedding/label keys.")
        print("Please open this script and set --embed-key / --label-key manually")
        print(f"using one of the keys printed above: {keys}")
        sys.exit(1)

    return embed_key, label_key


def cosine_sim_matrix(X):
    """L2-normalize rows, then compute full pairwise cosine similarity matrix."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1e-8
    Xn = X / norms
    return Xn @ Xn.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="output/grumblefish_embed_cache.npz",
                     help="Path to the .npz embedding cache")
    ap.add_argument("--embed-key", default=None, help="Override auto-detected embeddings key")
    ap.add_argument("--label-key", default=None, help="Override auto-detected labels key")
    ap.add_argument("--max-samples", type=int, default=8000,
                     help="Subsample to this many rows before computing the full "
                          "pairwise similarity matrix (avoids O(n^2) blowup on huge val sets)")
    ap.add_argument("--out", default="genuine_impostor_hist.png")
    args = ap.parse_args()

    data = load_cache(args.cache)

    embed_key = args.embed_key or None
    label_key = args.label_key or None
    if embed_key is None or label_key is None:
        auto_e, auto_l = guess_fields(data)
        embed_key = embed_key or auto_e
        label_key = label_key or auto_l

    X = np.asarray(data[embed_key])
    y = np.asarray(data[label_key])
    print(f"\nUsing embed_key='{embed_key}' (shape {X.shape}), label_key='{label_key}' (shape {y.shape})")

    if X.shape[0] != y.shape[0]:
        raise ValueError(f"Row mismatch: embeddings has {X.shape[0]} rows, labels has {y.shape[0]}")

    n = X.shape[0]
    if n > args.max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, size=args.max_samples, replace=False)
        X, y = X[idx], y[idx]
        print(f"Subsampled to {args.max_samples} rows for pairwise comparison "
              f"(full set would be {n*n:,} pairs)")

    print("Computing pairwise cosine similarity matrix...")
    sim = cosine_sim_matrix(X)

    same_id = y[:, None] == y[None, :]
    iu = np.triu_indices_from(sim, k=1)  # upper triangle, exclude diagonal (self-pairs)

    genuine_mask = same_id[iu]
    genuine_sims = sim[iu][genuine_mask]
    impostor_sims = sim[iu][~genuine_mask]

    print(f"\nGenuine pairs:  {len(genuine_sims):,}")
    print(f"Impostor pairs: {len(impostor_sims):,}")
    print(f"Genuine  mean={genuine_sims.mean():.4f}  std={genuine_sims.std():.4f}  "
          f"median={np.median(genuine_sims):.4f}")
    print(f"Impostor mean={impostor_sims.mean():.4f}  std={impostor_sims.std():.4f}  "
          f"median={np.median(impostor_sims):.4f}")

    # Simple separability signal: overlap of the two distributions.
    # d-prime style separation: (mean_diff) / (pooled std)
    pooled_std = np.sqrt((genuine_sims.std()**2 + impostor_sims.std()**2) / 2)
    d_prime = (genuine_sims.mean() - impostor_sims.mean()) / pooled_std if pooled_std > 0 else float("nan")
    print(f"\nApprox separation (d'): {d_prime:.3f}")
    print("  (rule of thumb: <0.5 = heavy overlap/poor discriminability, "
          "~1.0 = moderate, >1.5 = good separation)")

    plt.figure(figsize=(9, 5))
    plt.hist(impostor_sims, bins=100, alpha=0.55, density=True, label="Impostor (different identity)")
    plt.hist(genuine_sims, bins=100, alpha=0.55, density=True, label="Genuine (same identity)")
    plt.axvline(0.5, color="black", linestyle="--", linewidth=1, label="Current RECOG_THRESHOLD (0.50)")
    plt.xlabel("Cosine similarity")
    plt.ylabel("Density")
    plt.title("Genuine vs. Impostor cosine similarity — grumblefish embeddings")
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"\nSaved plot -> {args.out}")


if __name__ == "__main__":
    main()
