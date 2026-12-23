"""Lane marking and road-stud detection for night drive frames.

Methods:
- Lane markings:
    1. `"yolo"`: Ultralytics YOLO model fine-tuned on CeyMo / Roboflow
       road-marking datasets (supports both detection boxes and seg masks).
    2. `"fallback_threshold"`: documented OpenCV white/yellow brightness
       thresholding inside a road region of interest (works without training).
- Studs / reflectors:
    - `"heuristic_bright_blob"`: HEURISTIC detector that looks for bright,
      compact connected components near the left/right edges of the road ROI.
      It does not use a learned stud classifier and can confuse glare,
      headlight reflections, or wet patches with studs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class DetectionResult:
    """Per-frame detection output in full-frame pixel coordinates."""

    marking_mask: np.ndarray
    marking_boxes: list[tuple[int, int, int, int, float, str]] = field(default_factory=list)
    stud_blobs: list[tuple[int, int, int]] = field(default_factory=list)  # (cx, cy, area_px)
    roi_y_range: tuple[float, float] = (0.55, 0.95)
    marking_method: str = "fallback_threshold"
    stud_method: str = "heuristic_bright_blob"


def get_roi_bounds(height: int, roi_y_range: tuple[float, float]) -> tuple[int, int]:
    """Convert normalized `(y_start, y_end)` fractions to pixel row indices."""
    y0 = max(0, min(height - 1, int(round(height * roi_y_range[0]))))
    y1 = max(y0 + 1, min(height, int(round(height * roi_y_range[1]))))
    return y0, y1


def load_yolo_model(weights_path: str | Path) -> Any:
    """Load an Ultralytics YOLO weights file from local disk."""
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"YOLO weights not found at {path}. Train with `python train.py` "
            "or set detection.mode: fallback in config.yaml."
        )
    from ultralytics import YOLO

    return YOLO(str(path))


def detect_markings_fallback(
    frame_bgr: np.ndarray,
    roi_y_range: tuple[float, float] = (0.55, 0.95),
    white_min_l: int = 185,
    yellow_sat_min: int = 90,
    min_box_area_px: int = 40,
    local_diff_min: int = 22,
) -> tuple[np.ndarray, list[tuple[int, int, int, int, float, str]]]:
    """Local-contrast + colour thresholding fallback inside the road ROI.

    Detects:
    - White markings: pixels noticeably brighter than their local neighborhood
      (L - blurred_L >= local_diff_min) AND above a floor (L >= max(100, white_min_l - 65)).
      Subtracting a broad Gaussian background rejects smooth headlight pools
      on asphalt while keeping thin lane lines and dashed centerlines.
    - Yellow markings: warm hue (HSV H in [15, 40]), sufficient saturation
      (S >= yellow_sat_min), and mid-to-high value (V >= 110).
    """
    h, w = frame_bgr.shape[:2]
    y0, y1 = get_roi_bounds(h, roi_y_range)
    roi = frame_bgr[y0:y1, :]

    hls = cv2.cvtColor(roi, cv2.COLOR_BGR2HLS)
    l_chan = hls[:, :, 1].astype(np.float32)
    local_bg = cv2.GaussianBlur(l_chan, (31, 31), 0)
    local_diff = l_chan - local_bg
    l_floor = max(100, int(white_min_l) - 65)
    white_mask = ((local_diff >= local_diff_min) & (l_chan >= l_floor)).astype(np.uint8) * 255

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    yellow_mask = cv2.inRange(
        hsv,
        np.array([15, yellow_sat_min, 110], dtype=np.uint8),
        np.array([40, 255, 255], dtype=np.uint8),
    )

    combined = cv2.bitwise_or(white_mask, yellow_mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[y0:y1, :] = combined

    boxes: list[tuple[int, int, int, int, float, str]] = []
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=8)
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_box_area_px:
            continue
        x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y = int(stats[label_idx, cv2.CC_STAT_TOP]) + y0
        bw = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        boxes.append((x, y, x + bw, y + bh, 1.0, "marking_fallback"))

    return full_mask, boxes


def detect_markings_yolo(
    frame_bgr: np.ndarray,
    model: Any,
    conf_threshold: float = 0.25,
    roi_y_range: tuple[float, float] = (0.55, 0.95),
) -> tuple[np.ndarray, list[tuple[int, int, int, int, float, str]]]:
    """Run an Ultralytics YOLO model and build a road-ROI marking mask."""
    h, w = frame_bgr.shape[:2]
    y0, y1 = get_roi_bounds(h, roi_y_range)
    full_mask = np.zeros((h, w), dtype=np.uint8)
    boxes_out: list[tuple[int, int, int, int, float, str]] = []

    results = model.predict(source=frame_bgr, conf=conf_threshold, verbose=False)
    if not results:
        return full_mask, boxes_out

    res = results[0]
    names = getattr(res, "names", {}) or {}

    # Prefer segmentation masks when the fine-tuned model provides them.
    if getattr(res, "masks", None) is not None and res.masks is not None:
        mask_data = res.masks.data.cpu().numpy()
        for m in mask_data:
            resized = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
            full_mask[resized >= 0.5] = 255

    if getattr(res, "boxes", None) is not None and res.boxes is not None:
        for box in res.boxes:
            x1, y1b, x2, y2b = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = str(names.get(cls_id, cls_id))
            boxes_out.append((x1, y1b, x2, y2b, round(conf, 3), label))
            if getattr(res, "masks", None) is None or res.masks is None:
                # For box-only models, fill the box inside the road ROI.
                bx0, bx1 = max(0, x1), min(w, x2)
                by0, by1 = max(y0, y1b), min(y1, y2b)
                if bx1 > bx0 and by1 > by0:
                    full_mask[by0:by1, bx0:bx1] = 255

    # Always clip mask to the configured road ROI.
    clipped = np.zeros((h, w), dtype=np.uint8)
    clipped[y0:y1, :] = full_mask[y0:y1, :]
    return clipped, boxes_out


def detect_studs_heuristic(
    frame_bgr: np.ndarray,
    roi_y_range: tuple[float, float] = (0.55, 0.95),
    edge_band_frac: float = 0.30,
    brightness_threshold: int = 220,
    min_area_px: int = 6,
    max_area_px: int = 120,
    max_aspect_ratio: float = 3.0,
) -> list[tuple[int, int, int]]:
    """HEURISTIC bright-blob detector for road studs / reflectors near road edges.

    Looks only inside the left and right edge bands of the road ROI and keeps
    bright, compact blobs within `[min_area_px, max_area_px]` and moderate
    aspect ratio. Returns `(cx, cy, area_px)` tuples in full-frame coordinates.
    """
    h, w = frame_bgr.shape[:2]
    y0, y1 = get_roi_bounds(h, roi_y_range)
    gray = cv2.cvtColor(frame_bgr[y0:y1, :], cv2.COLOR_BGR2GRAY)

    _, bright = cv2.threshold(gray, brightness_threshold, 255, cv2.THRESH_BINARY)
    band_w = max(1, int(round(w * edge_band_frac)))

    # Keep only left and right road-edge bands.
    edge_mask = np.zeros_like(bright)
    edge_mask[:, :band_w] = 255
    edge_mask[:, w - band_w :] = 255
    masked = cv2.bitwise_and(bright, edge_mask)

    blobs: list[tuple[int, int, int]] = []
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(masked, connectivity=8)
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if not (min_area_px <= area <= max_area_px):
            continue
        bw = max(1, int(stats[label_idx, cv2.CC_STAT_WIDTH]))
        bh = max(1, int(stats[label_idx, cv2.CC_STAT_HEIGHT]))
        aspect = max(bw / bh, bh / bw)
        if aspect > max_aspect_ratio:
            continue
        cx = int(round(float(centroids[label_idx][0])))
        cy = int(round(float(centroids[label_idx][1]))) + y0
        blobs.append((cx, cy, area))

    return blobs


def detect_frame(
    frame_bgr: np.ndarray,
    cfg: dict[str, Any],
    yolo_model: Any | None = None,
) -> DetectionResult:
    """Run lane-marking detection and heuristic stud detection on one frame."""
    det_cfg = cfg.get("detection", {})
    roi_vals = det_cfg.get("roi_y_range", [0.55, 0.95])
    roi_y_range = (float(roi_vals[0]), float(roi_vals[1]))
    mode = str(det_cfg.get("mode", "fallback")).lower()

    if mode == "yolo":
        if yolo_model is None:
            yolo_model = load_yolo_model(det_cfg.get("yolo_weights", "models/ceymo_yolo.pt"))
        mask, boxes = detect_markings_yolo(
            frame_bgr,
            model=yolo_model,
            conf_threshold=float(det_cfg.get("yolo_conf_threshold", 0.25)),
            roi_y_range=roi_y_range,
        )
        marking_method = "yolo"
    else:
        mask, boxes = detect_markings_fallback(
            frame_bgr,
            roi_y_range=roi_y_range,
            white_min_l=int(det_cfg.get("white_min_l", 185)),
            yellow_sat_min=int(det_cfg.get("yellow_sat_min", 90)),
        )
        marking_method = "fallback_threshold"

    studs = detect_studs_heuristic(
        frame_bgr,
        roi_y_range=roi_y_range,
        edge_band_frac=float(det_cfg.get("stud_edge_band_frac", 0.30)),
        brightness_threshold=int(det_cfg.get("stud_brightness_threshold", 220)),
        min_area_px=int(det_cfg.get("stud_min_area_px", 6)),
        max_area_px=int(det_cfg.get("stud_max_area_px", 120)),
    )

    return DetectionResult(
        marking_mask=mask,
        marking_boxes=boxes,
        stud_blobs=studs,
        roi_y_range=roi_y_range,
        marking_method=marking_method,
        stud_method="heuristic_bright_blob",
    )
