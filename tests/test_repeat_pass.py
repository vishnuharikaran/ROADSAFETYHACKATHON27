"""Unit tests for Stage 5: repeat-pass alignment and ranking stability."""

from __future__ import annotations

import pandas as pd

from screener.repeat_pass import (
    align_two_passes,
    compare_multiple_passes,
    compute_pairwise_stability,
)


def _make_pass(scores: list[float], lat_offset: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "segment_id": list(range(len(scores))),
            "lat": [12.9700 + i * 0.001 + lat_offset for i in range(len(scores))],
            "lon": [77.5900] * len(scores),
            "visibility_score": scores,
        }
    )


def test_align_two_passes_respects_tolerance() -> None:
    p1 = _make_pass([0.2, 0.5, 0.8])
    # ~11 m shift north (within 50 m tolerance)
    p2 = _make_pass([0.25, 0.45, 0.85], lat_offset=0.0001)
    aligned = align_two_passes(p1, p2, match_tolerance_m=50.0)
    assert len(aligned) == 3

    # ~556 m shift north (completely disjoint, outside 50 m tolerance)
    p_far = _make_pass([0.2, 0.5, 0.8], lat_offset=0.005)
    assert len(align_two_passes(p1, p_far, match_tolerance_m=50.0)) == 0


def test_pairwise_stability_perfect_monotonic_agreement() -> None:
    scores_a = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
    scores_b = [s + 0.02 for s in scores_a]
    p1 = _make_pass(scores_a)
    p2 = _make_pass(scores_b)

    stats, _ = compute_pairwise_stability(p1, p2, "pass1", "pass2", worst_k=10)
    assert stats.aligned_segments == 12
    assert stats.spearman_rho == 1.0
    assert stats.worst_k_overlap == 10
    assert stats.worst_k_overlap_frac == 1.0


def test_compare_multiple_passes_three_drives() -> None:
    p1 = _make_pass([0.1, 0.4, 0.8, 0.9])
    p2 = _make_pass([0.15, 0.35, 0.75, 0.92])
    p3 = _make_pass([0.12, 0.38, 0.82, 0.88])

    pairs, summary = compare_multiple_passes({"p1": p1, "p2": p2, "p3": p3}, worst_k=2)
    assert len(pairs) == 3  # (p1,p2), (p1,p3), (p2,p3)
    assert "pass_agreement" in summary.columns
    assert int(summary.loc[0, "passes_matched"]) == 3
