"""Image quantization implementations and perceptual quality benchmarks."""

from dataclasses import dataclass
import math
import time

import numpy as np
from skimage.metrics import structural_similarity as ssim


@dataclass(frozen=True)
class QuantizationResult:
    """Output image, palette, quality metrics, and runtime for one quantizer."""

    method: str
    k: int
    quantized: np.ndarray
    palette: np.ndarray
    psnr_db: float
    ssim_score: float
    rmse: float
    runtime_ms: float


def make_synthetic_scene(width: int = 240, height: int = 160) -> np.ndarray:
    """Create a deterministic scene combining smooth gradients, shapes, and fine edges."""
    yy, xx = np.mgrid[0:height, 0:width]
    r = 40 + 185 * (xx / max(1, width - 1))
    g = 55 + 165 * (yy / max(1, height - 1))
    b = 190 - 130 * (xx / max(1, width - 1)) * (yy / max(1, height - 1))
    img = np.stack([r, g, b], axis=-1)

    # Coral circle
    circle = ((xx - width * 0.28) ** 2 + (yy - height * 0.45) ** 2) <= (min(width, height) * 0.24) ** 2
    img[circle] = [244, 63, 94]

    # Emerald rectangle + sky stripe
    img[int(height * 0.18) : int(height * 0.56), int(width * 0.56) : int(width * 0.88)] = [16, 185, 129]
    img[int(height * 0.66) : int(height * 0.84), int(width * 0.16) : int(width * 0.84)] = [56, 189, 248]

    # Crisp amber diagonal diamond
    diamond = (np.abs(xx - width * 0.62) + np.abs(yy - height * 0.58)) <= min(width, height) * 0.20
    img[diamond] = [245, 158, 11]

    return np.clip(img, 0, 255).astype(np.uint8)


def _compute_metrics(reference: np.ndarray, candidate: np.ndarray) -> tuple[float, float, float]:
    ref_f = reference.astype(np.float64)
    cand_f = candidate.astype(np.float64)
    mse = float(np.mean((ref_f - cand_f) ** 2))
    rmse = math.sqrt(mse)
    psnr = 99.0 if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)
    ssim_val = float(ssim(reference, candidate, channel_axis=-1, data_range=255))
    return round(psnr, 2), round(ssim_val, 4), round(rmse, 2)


def quantize_uniform(image: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Quantize RGB colors using uniform per-channel levels."""
    levels = max(2, round(k ** (1.0 / 3.0)))
    step = 255.0 / (levels - 1)
    idx = np.round(image.astype(np.float64) / step)
    quantized = np.clip(idx * step, 0, 255).astype(np.uint8)
    unique_cols = np.unique(quantized.reshape(-1, 3), axis=0)
    return quantized, unique_cols[:k]


def quantize_median_cut(image: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Quantize colors via recursive median-cut splits along widest RGB channel."""
    pixels = image.reshape(-1, 3).astype(np.float64)
    buckets: list[np.ndarray] = [pixels]

    while len(buckets) < k:
        # Split the bucket with the largest color range across any RGB channel
        widest_idx = max(
            range(len(buckets)),
            key=lambda i: float(np.max(np.ptp(buckets[i], axis=0))) if len(buckets[i]) > 1 else -1.0,
        )
        bucket = buckets.pop(widest_idx)
        if len(bucket) <= 1:
            buckets.append(bucket)
            break
        channel = int(np.argmax(np.ptp(bucket, axis=0)))
        order = np.argsort(bucket[:, channel], kind="mergesort")
        sorted_bucket = bucket[order]
        mid = len(sorted_bucket) // 2
        buckets.append(sorted_bucket[:mid])
        buckets.append(sorted_bucket[mid:])

    palette = np.array([np.mean(b, axis=0) for b in buckets], dtype=np.float64)
    dists = np.sum((pixels[:, None, :] - palette[None, :, :]) ** 2, axis=2)
    labels = np.argmin(dists, axis=1)
    quantized = np.clip(np.round(palette[labels]), 0, 255).astype(np.uint8).reshape(image.shape)
    return quantized, np.clip(np.round(palette), 0, 255).astype(np.uint8)


def quantize_kmeans(image: np.ndarray, k: int, max_iter: int = 18, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Quantize colors with deterministic seeded K-Means clustering."""
    pixels = image.reshape(-1, 3).astype(np.float64)
    rng = np.random.default_rng(seed)
    sample_n = min(len(pixels), 4000)
    sample_idx = rng.choice(len(pixels), size=sample_n, replace=False)
    sample = pixels[sample_idx]

    init_idx = rng.choice(len(sample), size=min(k, len(sample)), replace=False)
    centers = sample[init_idx].copy()

    for _ in range(max_iter):
        dists = np.sum((sample[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        next_centers = centers.copy()
        for c_id in range(len(centers)):
            members = sample[labels == c_id]
            if len(members) > 0:
                next_centers[c_id] = np.mean(members, axis=0)
        if np.allclose(next_centers, centers, atol=0.25):
            centers = next_centers
            break
        centers = next_centers

    full_dists = np.sum((pixels[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    full_labels = np.argmin(full_dists, axis=1)
    quantized = np.clip(np.round(centers[full_labels]), 0, 255).astype(np.uint8).reshape(image.shape)
    return quantized, np.clip(np.round(centers), 0, 255).astype(np.uint8)


def benchmark_quantizers(
    image: np.ndarray | None = None,
    k_values: tuple[int, ...] = (4, 8, 16, 32),
) -> list[QuantizationResult]:
    """Run all 3 quantization methods across palette sizes and record PSNR, SSIM, and speed."""
    src = image if image is not None else make_synthetic_scene()
    methods = [
        ("Uniform", quantize_uniform),
        ("Median-Cut", quantize_median_cut),
        ("K-Means", quantize_kmeans),
    ]
    results: list[QuantizationResult] = []
    for k in k_values:
        for name, fn in methods:
            t0 = time.perf_counter()
            out, palette = fn(src, k)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            psnr_db, ssim_score, rmse = _compute_metrics(src, out)
            results.append(
                QuantizationResult(
                    method=name,
                    k=k,
                    quantized=out,
                    palette=palette,
                    psnr_db=psnr_db,
                    ssim_score=ssim_score,
                    rmse=rmse,
                    runtime_ms=round(elapsed_ms, 2),
                )
            )
    return results
