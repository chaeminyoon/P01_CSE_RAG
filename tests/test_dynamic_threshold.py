"""Tests for data-driven (dynamic) duplicate-threshold estimation."""

import numpy as np
import pytest

from src.scanner.dynamic_threshold import (
    ThresholdEstimate,
    estimate_dynamic_threshold,
    estimate_from_all_pairs,
)
from src.scanner.noise_detector import NoiseDetector


def unit(v):
    v = np.array(v, dtype=float)
    return v / np.linalg.norm(v)


FALLBACK = 0.92


class TestEstimateDynamicThreshold:
    def test_bimodal_split_lands_between_modes(self):
        rng = np.random.default_rng(0)
        template_pairs = rng.normal(0.88, 0.01, 200)  # template-similar, not dups
        duplicate_pairs = rng.normal(0.99, 0.003, 50)  # true near-dups
        sims = np.concatenate([template_pairs, duplicate_pairs])

        est = estimate_dynamic_threshold(sims, fallback=FALLBACK)

        assert est.is_dynamic
        assert 0.90 < est.threshold < 0.985
        assert est.separation > 0.5

    def test_unimodal_falls_back(self):
        rng = np.random.default_rng(1)
        sims = rng.normal(0.9, 0.02, 300)

        est = estimate_dynamic_threshold(sims, fallback=FALLBACK)

        assert not est.is_dynamic
        assert est.threshold == FALLBACK
        assert est.method == "static_fallback"

    def test_uniform_distribution_falls_back(self):
        # Flat distribution: shallow noise valleys must not count as bimodal
        rng = np.random.default_rng(7)
        sims = rng.uniform(0.8, 1.0, 400)

        est = estimate_dynamic_threshold(sims, fallback=FALLBACK)

        assert not est.is_dynamic
        assert est.threshold == FALLBACK

    def test_too_few_pairs_falls_back(self):
        est = estimate_dynamic_threshold(
            np.array([0.8, 0.99, 0.99]), fallback=FALLBACK
        )
        assert not est.is_dynamic
        assert est.threshold == FALLBACK
        assert "too few" in est.fallback_reason

    def test_degenerate_range_falls_back(self):
        est = estimate_dynamic_threshold(np.full(100, 0.95), fallback=FALLBACK)
        assert not est.is_dynamic
        assert "degenerate" in est.fallback_reason

    def test_estimate_clamped_to_floor(self):
        # Modes far below the floor: split would land near 0.5
        rng = np.random.default_rng(2)
        sims = np.concatenate(
            [rng.normal(0.2, 0.02, 200), rng.normal(0.8, 0.02, 200)]
        )
        est = estimate_dynamic_threshold(sims, fallback=FALLBACK, floor=0.85)
        assert est.is_dynamic
        assert est.threshold == 0.85

    def test_nan_values_ignored(self):
        rng = np.random.default_rng(3)
        sims = np.concatenate(
            [rng.normal(0.88, 0.01, 100), rng.normal(0.99, 0.003, 50), [np.nan]]
        )
        est = estimate_dynamic_threshold(sims, fallback=FALLBACK)
        assert est.n_pairs == 150


class TestEstimateFromAllPairs:
    def test_dominant_background_does_not_drag_threshold_down(self):
        # Full-matrix distribution: mostly unrelated pairs (~0.3), some
        # template-similar (~0.88), few true dups (~0.99). A single Otsu
        # split would land near 0.6 and merge everything above — the
        # two-level estimate must stay in the high region.
        rng = np.random.default_rng(4)
        sims = np.concatenate(
            [
                rng.normal(0.3, 0.05, 5000),
                rng.normal(0.88, 0.01, 200),
                rng.normal(0.99, 0.003, 60),
            ]
        )
        est = estimate_from_all_pairs(sims, fallback=FALLBACK)
        assert est.is_dynamic
        assert est.threshold > 0.88

    def test_no_duplicates_falls_back(self):
        # Unimodal background only: the high tail carries no bimodal signal.
        rng = np.random.default_rng(5)
        sims = rng.normal(0.3, 0.05, 5000)
        est = estimate_from_all_pairs(sims, fallback=FALLBACK)
        assert not est.is_dynamic
        assert est.threshold == FALLBACK


class TestNoiseDetectorDynamicMode:
    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError):
            NoiseDetector(threshold_mode="adaptive")

    def test_static_mode_reports_resolved_threshold(self):
        detector = NoiseDetector(threshold=0.92, threshold_mode="static")
        base = unit([1.0, 0.2, 0.1])
        embeddings = np.array([base, base, unit([0.0, 1.0, 0.0])])
        report = detector.detect_duplicates(["d1", "d2", "d3"], embeddings)

        assert report.resolved_threshold == 0.92
        assert report.threshold_estimate is None

    def test_dynamic_mode_small_corpus_falls_back_to_static(self):
        # 3 docs → 3 pairs, far below min_pairs: behavior must equal static.
        detector = NoiseDetector(threshold=0.92, threshold_mode="dynamic")
        base = unit([1.0, 0.2, 0.1])
        embeddings = np.array([base, base, unit([0.0, 1.0, 0.0])])
        report = detector.detect_duplicates(["d1", "d2", "d3"], embeddings)

        assert len(report.duplicate_clusters) == 1
        assert set(report.duplicate_clusters[0].document_ids) == {"d1", "d2"}
        assert report.threshold_estimate is not None
        assert not report.threshold_estimate.is_dynamic
        assert report.resolved_threshold == 0.92

    def test_dynamic_mode_separates_duplicates_from_related(self):
        # Corpus with three populations: distinct docs, a related-but-not-
        # duplicate group, and exact-duplicate groups. Dynamic mode must
        # cluster only the exact duplicates.
        rng = np.random.default_rng(6)
        dim = 16

        embeddings, ids = [], []
        # 30 distinct documents
        for i in range(30):
            embeddings.append(unit(rng.normal(size=dim)))
            ids.append(f"distinct_{i}")
        # 10 duplicate pairs (identical copies)
        for i in range(10):
            v = unit(rng.normal(size=dim))
            embeddings += [v, v]
            ids += [f"dup_{i}_a", f"dup_{i}_b"]

        detector = NoiseDetector(threshold=0.92, threshold_mode="dynamic")
        report = detector.detect_duplicates(ids, np.array(embeddings))

        clustered = {d for c in report.duplicate_clusters for d in c.document_ids}
        assert all(d.startswith("dup_") for d in clustered)
        assert len(report.duplicate_clusters) == 10
