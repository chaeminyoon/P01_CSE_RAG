"""
Data-driven (dynamic) duplicate-threshold estimation.

Instead of one fixed cosine cutoff for every corpus, estimate the cutoff
per scan from the corpus's own pair-similarity distribution: a Gaussian-KDE
density over the candidate-pair cosines exposes the valley separating the
near-duplicate mode from the merely-related mode, and the threshold is
placed at the deepest point of that valley. This adapts to the embedding
model's similarity scale (e5-family compresses unrelated passages to ~0.80
while other models sit near 0.2) without per-model calibration constants.

Valley detection is used instead of Otsu's criterion deliberately: on real
corpora the related-pair mass is wide and the duplicate mode is narrow and
small, a shape where Otsu's between-class variance lands its split inside
the related mass (measured on this repo's controlled eval corpus: Otsu cut
at 0.911 inside the related pairs, while the true empty gap sits at
0.97–0.99). The KDE valley finds the gap directly.

Guards fall back to the static (model-calibrated) threshold whenever the
distribution carries no reliable signal: too few pairs, a degenerate range,
fewer than two density modes, or a valley that is not deep enough relative
to its adjacent peaks. Dynamic mode therefore never produces a cutoff from
noise — it only overrides the static value when the data clearly shows two
separated populations.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from config import get_logger

logger = get_logger("scanner.dynamic_threshold")

# Estimates are clamped into this band: below the floor a cutoff would
# merge merely-related documents; above the ceiling only byte-identical
# copies would ever match.
DEFAULT_FLOOR = 0.85
DEFAULT_CEILING = 0.995
DEFAULT_MIN_PAIRS = 30
# Valley depth = 1 - density(valley)/min(adjacent peak densities).
# A uniform distribution scores ~0.1 and heavily-overlapping modes stay
# below ~0.6; a genuine gap between populations scores 0.9+.
DEFAULT_MIN_SEPARATION = 0.75

# KDE internals. Bandwidth is Silverman's rule scaled down by _BW_SCALE:
# at full Silverman width the tails of a tall, narrow duplicate spike leak
# into the valley and hide it (measured depth 0.53 on the eval corpus vs
# 0.97 when scaled).
_BINS = 512
_BW_SCALE = 0.6
_PEAK_FRAC = 0.05


@dataclass
class ThresholdEstimate:
    """Outcome of a dynamic threshold estimation."""

    threshold: float
    method: str  # "kde_valley" or "static_fallback"
    n_pairs: int
    separation: float  # valley depth ∈ [0, 1]; 0.0 on fallback
    fallback_reason: Optional[str] = None

    @property
    def is_dynamic(self) -> bool:
        return self.method == "kde_valley"


def _kde_valley(sims: np.ndarray) -> Tuple[Optional[float], float]:
    """
    Locate the valley between the two highest-similarity density modes.

    Returns (threshold, depth) where depth ∈ [0, 1] measures how far the
    valley density drops below the lower of its two adjacent peaks;
    (None, 0.0) when the smoothed density has fewer than two modes.
    """
    n = len(sims)
    std = float(np.std(sims))
    q75, q25 = np.percentile(sims, [75, 25])
    iqr = float(q75 - q25)
    scale = min(std, iqr / 1.34) if iqr > 0 else std
    if scale <= 0:
        return None, 0.0
    bandwidth = 0.9 * scale * n ** (-0.2) * _BW_SCALE

    pad = 3 * bandwidth
    hist, edges = np.histogram(
        sims, bins=_BINS, range=(float(sims.min()) - pad, float(sims.max()) + pad)
    )
    centers = (edges[:-1] + edges[1:]) / 2
    bin_width = edges[1] - edges[0]
    k_half = max(1, int(np.ceil(4 * bandwidth / bin_width)))
    kernel = np.exp(
        -0.5 * (np.arange(-k_half, k_half + 1) * bin_width / bandwidth) ** 2
    )
    density = np.convolve(hist, kernel, mode="same")

    peaks = [
        i
        for i in range(1, len(density) - 1)
        if density[i] >= density[i - 1] and density[i] > density[i + 1]
    ]
    # Drop noise bumps so tiny fluctuations never define the "duplicate mode"
    peaks = [i for i in peaks if density[i] >= _PEAK_FRAC * density.max()]
    if len(peaks) < 2:
        return None, 0.0

    top, left = peaks[-1], peaks[-2]
    valley = left + int(np.argmin(density[left : top + 1]))
    depth = 1.0 - float(density[valley]) / float(min(density[left], density[top]))
    return float(centers[valley]), depth


def estimate_dynamic_threshold(
    similarities: np.ndarray,
    fallback: float,
    floor: float = DEFAULT_FLOOR,
    ceiling: float = DEFAULT_CEILING,
    min_pairs: int = DEFAULT_MIN_PAIRS,
    min_separation: float = DEFAULT_MIN_SEPARATION,
) -> ThresholdEstimate:
    """
    Estimate a duplicate cutoff from candidate-pair cosine similarities.

    Intended for distributions where every pair is already a duplicate
    *candidate* (e.g. MinHash/LSH lexical candidates): the valley separates
    true near-duplicates from template-similar non-duplicates.

    Args:
        similarities: 1-D array of pairwise cosine similarities
        fallback: static threshold used when no reliable estimate exists
        floor / ceiling: clamp band for the estimate
        min_pairs: minimum sample size for estimation
        min_separation: minimum valley depth to accept the split

    Returns:
        ThresholdEstimate (method="static_fallback" when guards trip)
    """
    sims = np.asarray(similarities, dtype=float).ravel()
    sims = sims[np.isfinite(sims)]
    n = len(sims)

    def _fall_back(reason: str) -> ThresholdEstimate:
        logger.info(
            f"Dynamic threshold fallback ({reason}); using static {fallback:.3f}"
        )
        return ThresholdEstimate(
            threshold=fallback,
            method="static_fallback",
            n_pairs=n,
            separation=0.0,
            fallback_reason=reason,
        )

    if n < min_pairs:
        return _fall_back(f"too few pairs ({n} < {min_pairs})")
    if float(np.ptp(sims)) < 1e-6:
        return _fall_back("degenerate similarity range")

    threshold, depth = _kde_valley(sims)
    if threshold is None:
        return _fall_back("no bimodal structure (fewer than two density modes)")
    if depth < min_separation:
        return _fall_back(
            f"valley too shallow (depth={depth:.2f} < {min_separation})"
        )

    # Refinement: when three or more populations span the range (background
    # tail, related, duplicates), the global bandwidth is too wide to
    # resolve the upper clusters and the first valley separates background
    # from everything else. Zoom into the region above the valley and
    # re-estimate while it keeps splitting into two deep modes — the final
    # valley then lies between the top two populations.
    region = sims
    for _ in range(3):
        upper = region[region >= threshold]
        if len(upper) < min_pairs:
            break
        refined, refined_depth = _kde_valley(upper)
        if refined is None or refined_depth < min_separation or refined <= threshold:
            break
        threshold, depth, region = refined, refined_depth, upper

    clamped = float(min(max(threshold, floor), ceiling))
    logger.info(
        f"Dynamic threshold estimated: {clamped:.3f} "
        f"(raw={threshold:.3f}, valley depth={depth:.2f}, n_pairs={n})"
    )
    return ThresholdEstimate(
        threshold=clamped, method="kde_valley", n_pairs=n, separation=depth
    )


def estimate_from_all_pairs(
    similarities: np.ndarray,
    fallback: float,
    floor: float = DEFAULT_FLOOR,
    ceiling: float = DEFAULT_CEILING,
    min_pairs: int = DEFAULT_MIN_PAIRS,
    min_separation: float = DEFAULT_MIN_SEPARATION,
) -> ThresholdEstimate:
    """
    Two-level estimate for a full O(n²) pair distribution, where unrelated
    pairs dominate (>95% of mass) and drown the duplicate mode: the KDE
    peak filter would discard the tiny duplicate spike as noise next to the
    background peak. Level 1 keeps only the top decile of similarities;
    level 2 runs the valley estimate inside it with the usual guards.
    (Measured on the eval corpus: direct estimation finds depth 0.001,
    the two-level estimate finds the true gap at 0.98 with depth 1.0.)
    """
    sims = np.asarray(similarities, dtype=float).ravel()
    sims = sims[np.isfinite(sims)]

    if len(sims) >= min_pairs:
        sims = sims[sims >= np.percentile(sims, 90)]
    return estimate_dynamic_threshold(
        sims, fallback, floor, ceiling, min_pairs, min_separation
    )
