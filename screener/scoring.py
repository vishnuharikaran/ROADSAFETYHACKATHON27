"""Relative headlight visibility scoring and per-segment aggregation.

All outputs are unitless relative screening scores in [0, 1]. This module does
NOT estimate physical retroreflectivity (mcd/lx/m^2), IRC compliance, or cost.

Formulas:
- Luminance contrast (Michelson-style, positive polarity, inside road ROI):
    contrast = clip((L_mark - L_road) / (L_mark + L_road + 1e-6), 0, 1)
  where L_mark is the median grayscale intensity of detected marking pixels
  and L_road is the median grayscale intensity of neighboring road pixels
  (a dilated ring around the marking mask, clipped to the road ROI).
- Line continuity (inside road ROI):
    continuity = (number of ROI rows containing >= 1 marking pixel) / roi_height
- Per-frame relative visibility score:
    score = w_contrast * contrast + w_continuity * continuity
  with weights normalized to sum to 1.0 (default 0.6 / 0.4).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from .detection import DetectionResult, get_roi_bounds


@dataclass
class FrameScore:
    """Per-frame relative visibility metrics (no physical units)."""

    marking_found: bool
    contrast_score: float
    continuity_score: float
    visibility_score: float
    stud_count: int
    marking_method: str
    stud_method: str
    exposure_assumption: str


def score_frame(
    frame_bgr: np.ndarray,
    detection: DetectionResult,
    contrast_weight: float = 0.6,
    continuity_weight: float = 0.4,
    neighbor_ring_px: int = 11,
    exposure_assumption: str = "auto-exposure (uncalibrated consumer dashcam/phone)",
) -> FrameScore:
    """Compute a unitless relative visibility score in [0, 1] for one frame."""
    h, w = frame_bgr.shape[:2]
    y0, y1 = get_roi_bounds(h, detection.roi_y_range)
    roi_gray = cv2.cvtColor(frame_bgr[y0:y1, :], cv2.COLOR_BGR2GRAY).astype(np.float32)
    roi_mask = (detection.marking_mask[y0:y1, :] > 0).astype(np.uint8)

    marking_pixels = roi_gray[roi_mask > 0]
    if marking_pixels.size == 0:
        return FrameScore(
            marking_found=False,
            contrast_score=0.0,
            continuity_score=0.0,
            visibility_score=0.0,
            stud_count=len(detection.stud_blobs),
            marking_method=detection.marking_method,
            stud_method=detection.stud_method,
            exposure_assumption=exposure_assumption,
        )

    # Neighboring road surface ring around the marking mask inside the ROI.
    ksize = max(3, int(neighbor_ring_px) | 1)  # force odd kernel >= 3
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    dilated = cv2.dilate(roi_mask, kernel)
    ring_mask = (dilated > 0) & (roi_mask == 0)

    if np.any(ring_mask):
        road_pixels = roi_gray[ring_mask]
    else:
        # Fallback to all non-marking pixels in ROI if ring hits ROI boundary.
        bg_mask = roi_mask == 0
        road_pixels = roi_gray[bg_mask] if np.any(bg_mask) else np.array([0.0], dtype=np.float32)

    l_mark = float(np.median(marking_pixels))
    l_road = float(np.median(road_pixels))
    contrast = float(np.clip((l_mark - l_road) / (l_mark + l_road + 1e-6), 0.0, 1.0))

    # Row-wise vertical continuity across the road ROI.
    rows_with_marking = int(np.count_nonzero(np.any(roi_mask > 0, axis=1)))
    continuity = float(rows_with_marking / max(1, roi_mask.shape[0]))

    w_sum = contrast_weight + continuity_weight
    if w_sum <= 0:
        raise ValueError("Sum of contrast_weight and continuity_weight must be positive.")
    wc = contrast_weight / w_sum
    wl = continuity_weight / w_sum
    visibility = float(np.clip(wc * contrast + wl * continuity, 0.0, 1.0))

    return FrameScore(
        marking_found=True,
        contrast_score=round(contrast, 4),
        continuity_score=round(continuity, 4),
        visibility_score=round(visibility, 4),
        stud_count=len(detection.stud_blobs),
        marking_method=detection.marking_method,
        stud_method=detection.stud_method,
        exposure_assumption=exposure_assumption,
    )


def aggregate_segments(frame_scores_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-frame scores into 100 m segment screening metrics.

    Required columns: `segment_id`, `lat`, `lon`, `visibility_score`,
    `contrast_score`, `continuity_score`, `marking_found`, `stud_count`,
    `exposure_assumption`.
    """
    valid = frame_scores_df.dropna(subset=["segment_id"]).copy()
    if valid.empty:
        return pd.DataFrame(
            columns=[
                "segment_id",
                "lat",
                "lon",
                "frames_used",
                "visibility_score",
                "missing_marking_frac",
                "median_contrast",
                "median_continuity",
                "median_stud_count",
                "exposure_assumption",
            ]
        )

    valid["segment_id"] = valid["segment_id"].astype(int)
    rows: list[dict[str, object]] = []

    for seg_id, grp in valid.groupby("segment_id", sort=True):
        frames_used = len(grp)
        missing_frac = 1.0 - float(grp["marking_found"].astype(bool).mean())
        rows.append(
            {
                "segment_id": int(seg_id),
                "lat": round(float(grp["lat"].median()), 6),
                "lon": round(float(grp["lon"].median()), 6),
                "frames_used": int(frames_used),
                "visibility_score": round(float(grp["visibility_score"].median()), 4),
                "missing_marking_frac": round(missing_frac, 4),
                "median_contrast": round(float(grp["contrast_score"].median()), 4),
                "median_continuity": round(float(grp["continuity_score"].median()), 4),
                "median_stud_count": round(float(grp["stud_count"].median()), 2),
                "exposure_assumption": str(grp["exposure_assumption"].iloc[0]),
            }
        )

    # Lower visibility score = higher repair priority (rank 1 is worst).
    out = pd.DataFrame(rows).sort_values(
        ["visibility_score", "missing_marking_frac"],
        ascending=[True, False],
    ).reset_index(drop=True)
    out["priority_rank"] = np.arange(1, len(out) + 1)
    return out
