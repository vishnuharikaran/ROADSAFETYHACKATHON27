"""Unit tests for Stage 4: relative visibility scoring and segment aggregation.

NOTE: All images used here are SYNTHETIC frames created solely to verify
the contrast, continuity, and aggregation formulas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from screener.detection import DetectionResult
from screener.scoring import aggregate_segments, score_frame


def test_score_frame_no_marking_returns_zero() -> None:
    frame = np.full((100, 200, 3), 25, dtype=np.uint8)
    det = DetectionResult(marking_mask=np.zeros((100, 200), dtype=np.uint8), roi_y_range=(0.5, 1.0))
    sc = score_frame(frame, det)
    assert sc.marking_found is False
    assert sc.contrast_score == 0.0
    assert sc.continuity_score == 0.0
    assert sc.visibility_score == 0.0


def test_score_frame_high_contrast_continuous_line_scores_higher() -> None:
    roi = (0.5, 1.0)
    base = np.full((100, 200, 3), 30, dtype=np.uint8)

    # Strong continuous stripe across full ROI height.
    strong = base.copy()
    strong[50:100, 95:105] = 240
    mask_strong = np.zeros((100, 200), dtype=np.uint8)
    mask_strong[50:100, 95:105] = 255
    s_strong = score_frame(strong, DetectionResult(marking_mask=mask_strong, roi_y_range=roi))

    # Faint broken stripe covering half the ROI height.
    weak = base.copy()
    weak[50:75, 95:105] = 65
    mask_weak = np.zeros((100, 200), dtype=np.uint8)
    mask_weak[50:75, 95:105] = 255
    s_weak = score_frame(weak, DetectionResult(marking_mask=mask_weak, roi_y_range=roi))

    assert s_strong.visibility_score > s_weak.visibility_score
    assert s_strong.contrast_score > s_weak.contrast_score
    assert abs(s_strong.continuity_score - 1.0) < 1e-6
    assert abs(s_weak.continuity_score - 0.5) < 1e-6


def test_aggregate_segments_ranks_worst_first_and_logs_exposure() -> None:
    df = pd.DataFrame(
        {
            "segment_id": [0, 0, 1, 1],
            "lat": [12.970, 12.970, 12.971, 12.971],
            "lon": [77.590, 77.590, 77.590, 77.590],
            "visibility_score": [0.7, 0.9, 0.0, 0.2],
            "contrast_score": [0.7, 0.9, 0.0, 0.2],
            "continuity_score": [0.8, 0.9, 0.0, 0.2],
            "marking_found": [True, True, False, True],
            "stud_count": [2, 2, 0, 1],
            "exposure_assumption": ["auto-exposure"] * 4,
        }
    )
    seg = aggregate_segments(df)
    assert list(seg["segment_id"]) == [1, 0]
    assert list(seg["priority_rank"]) == [1, 2]
    assert abs(float(seg.loc[0, "visibility_score"]) - 0.1) < 1e-6
    assert abs(float(seg.loc[0, "missing_marking_frac"]) - 0.5) < 1e-6
    assert seg.loc[0, "exposure_assumption"] == "auto-exposure"
