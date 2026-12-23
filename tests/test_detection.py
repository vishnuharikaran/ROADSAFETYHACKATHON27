"""Unit tests for Stage 3: fallback lane-marking detection and heuristic stud detector.

NOTE: Images created in these tests are SYNTHETIC frames used solely to verify
ROI clipping, thresholding, and blob filtering logic.
"""

from __future__ import annotations

import cv2
import numpy as np

from screener.detection import (
    detect_frame,
    detect_markings_fallback,
    detect_studs_heuristic,
)


def _synthetic_night_frame() -> np.ndarray:
    """Create a dark SYNTHETIC road frame (200x400) for unit tests."""
    return np.full((200, 400, 3), 25, dtype=np.uint8)


def test_fallback_detects_lane_marking_only_inside_roi() -> None:
    frame = _synthetic_night_frame()
    # Bright stripe inside road ROI (y in [110, 190]).
    cv2.rectangle(frame, (190, 120), (204, 185), (240, 240, 240), -1)
    # Bright distractor above road ROI (should be ignored).
    cv2.rectangle(frame, (50, 10), (120, 40), (255, 255, 255), -1)

    mask, boxes = detect_markings_fallback(frame, roi_y_range=(0.55, 0.95))
    assert mask[:110, :].sum() == 0
    assert mask[120:185, 190:204].mean() > 200
    assert len(boxes) >= 1


def test_heuristic_stud_detector_filters_edge_compact_blobs() -> None:
    frame = _synthetic_night_frame()
    # Valid compact bright stud near left road edge inside ROI.
    cv2.circle(frame, (30, 150), 3, (255, 255, 255), -1)
    # Bright blob in the center (outside edge bands -> should be ignored).
    cv2.circle(frame, (200, 150), 3, (255, 255, 255), -1)
    # Huge glare patch near right edge (area > max_area_px -> should be ignored).
    cv2.rectangle(frame, (340, 130), (390, 175), (255, 255, 255), -1)

    blobs = detect_studs_heuristic(
        frame,
        roi_y_range=(0.55, 0.95),
        edge_band_frac=0.30,
        brightness_threshold=220,
        min_area_px=6,
        max_area_px=120,
    )
    assert len(blobs) == 1
    cx, cy, _ = blobs[0]
    assert abs(cx - 30) <= 2
    assert abs(cy - 150) <= 2


def test_detect_frame_labels_methods_honestly() -> None:
    frame = _synthetic_night_frame()
    cfg = {"detection": {"mode": "fallback", "roi_y_range": [0.55, 0.95]}}
    res = detect_frame(frame, cfg)
    assert res.marking_method == "fallback_threshold"
    assert res.stud_method == "heuristic_bright_blob"
