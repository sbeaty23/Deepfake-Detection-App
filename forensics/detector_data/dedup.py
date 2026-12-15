"""Duplicate edges: exact pixel hash, perceptual hash (banded LSH), optional embeddings."""
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd


def exact_edges(df: pd.DataFrame):
    edges = []
    for _, idx in df.groupby("image_id").indices.items():
        for a, b in zip(idx[:-1], idx[1:]):
            edges.append((int(a), int(b)))
    return edges


def phash_edges(df: pd.DataFrame, max_dist: int = 6, max_bucket: int = 5000):
    if not 0 <= max_dist < 64:
        raise ValueError("Invalid perceptual hash distance")

    hashes = []

    for value in df["phash"]:
        if not isinstance(value, str) or len(value) != 16:
            raise ValueError(f"Invalid perceptual hash: {value}")

        hashes.append(int(value, 16))

    n_bands = max_dist + 1
    edges = set()

    for band in range(n_bands):
        lo = 64 * band // n_bands
        hi = 64 * (band + 1) // n_bands
        mask = (1 << (hi - lo)) - 1

        buckets = defaultdict(list)

        for i, value in enumerate(hashes):
            buckets[(value >> lo) & mask].append(i)

        for members in buckets.values():
            if len(members) > max_bucket:
                raise ValueError(
                    f"Oversized perceptual hash bucket: {len(members)}"
                )

            for i, j in combinations(members, 2):
                if (hashes[i] ^ hashes[j]).bit_count() <= max_dist:
                    edges.add((i, j))

    return sorted(edges)


def embedding_edges(emb: np.ndarray, thr: float, k: int = 10):
    """Cosine-similarity kNN edges. emb: (n, d) rows aligned with the manifest.
    Use DINOv2 for near-dup images, ArcFace for same-identity (thr ~0.4-0.5; calibrate!)."""
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-9)
    try:
        import faiss
        index = faiss.IndexFlatIP(emb.shape[1])
        index.add(emb.astype("float32"))
        sims, nbrs = index.search(emb.astype("float32"), k + 1)
    except ImportError:
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(emb)
        d, nbrs = nn.kneighbors(emb)
        sims = 1 - d
    edges = []
    for i in range(len(emb)):
        for s, j in zip(sims[i], nbrs[i]):
            if j != i and s >= thr:
                edges.append((i, int(j)))
    return edges