"""Output writers: ranked CSV, Folium priority map, and flagged segment images."""

from __future__ import annotations

from pathlib import Path

import cv2
import folium
import numpy as np
import pandas as pd

from .detection import DetectionResult, get_roi_bounds


def priority_color(score: float, flag_threshold: float = 0.35) -> str:
    """Map relative visibility score [0, 1] to a map marker color."""
    if score < flag_threshold:
        return "red"
    if score < flag_threshold + 0.20:
        return "orange"
    return "green"


def write_ranked_csv(segments_df: pd.DataFrame, out_path: str | Path) -> Path:
    """Write ranked segment screening results to CSV."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    df = segments_df.copy()
    if "pass_agreement" not in df.columns:
        df["pass_agreement"] = "single pass (not compared)"

    preferred_cols = [
        "priority_rank",
        "segment_id",
        "lat",
        "lon",
        "visibility_score",
        "frames_used",
        "missing_marking_frac",
        "pass_agreement",
        "median_contrast",
        "median_continuity",
        "median_stud_count",
        "exposure_assumption",
    ]
    ordered = [c for c in preferred_cols if c in df.columns] + [
        c for c in df.columns if c not in preferred_cols
    ]
    df[ordered].to_csv(path, index=False)
    return path


def write_priority_map(
    segments_df: pd.DataFrame,
    out_path: str | Path,
    flag_threshold: float = 0.35,
) -> Path:
    """Generate an interactive Folium HTML map colored by repair priority."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    valid = segments_df.dropna(subset=["lat", "lon"]).copy()
    if valid.empty:
        fmap = folium.Map(location=[0.0, 0.0], zoom_start=2, tiles=None)
    else:
        center = [float(valid["lat"].median()), float(valid["lon"].median())]
        # Esri public tiles require no API key and load reliably from local file:// HTML.
        fmap = folium.Map(location=center, zoom_start=14, tiles=None)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles &copy; Esri &mdash; Source: Esri, TomTom, Garmin, FAO, NOAA, USGS",
            name="Street Map (Esri)",
            show=True,
        ).add_to(fmap)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics",
            name="Satellite (Esri)",
            show=False,
        ).add_to(fmap)

        for row in valid.itertuples(index=False):
            score = float(row.visibility_score)
            color = priority_color(score, flag_threshold=flag_threshold)
            agreement = getattr(row, "pass_agreement", "single pass (not compared)")
            popup_html = (
                f"<b>Segment {int(row.segment_id)}</b> (Rank #{int(row.priority_rank)})<br>"
                f"Relative visibility: {score:.3f}<br>"
                f"Missing marking frac: {float(row.missing_marking_frac):.2f}<br>"
                f"Frames used: {int(row.frames_used)}<br>"
                f"Pass agreement: {agreement}<br>"
                f"<i>Screening score only — no mcd/lx/m^2</i>"
            )
            folium.CircleMarker(
                location=[float(row.lat), float(row.lon)],
                radius=7,
                color=color,
                fill=True,
                fill_color=color,
                fill_opacity=0.85,
                popup=folium.Popup(popup_html, max_width=280),
            ).add_to(fmap)

        folium.LayerControl().add_to(fmap)

    fmap.save(str(path))
    return path


def annotate_sample_frame(
    frame_bgr: np.ndarray,
    detection: DetectionResult,
    segment_id: int,
    frame_score: float,
) -> np.ndarray:
    """Overlay ROI, detected marking mask, heuristic stud dots, and relative score."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]
    y0, y1 = get_roi_bounds(h, detection.roi_y_range)

    # Tint detected lane markings green.
    overlay = vis.copy()
    overlay[detection.marking_mask > 0] = (0, 220, 0)
    vis = cv2.addWeighted(overlay, 0.45, vis, 0.55, 0)

    # Draw road ROI bounds.
    cv2.rectangle(vis, (0, y0), (w - 1, y1 - 1), (255, 200, 0), 1)

    # Draw heuristic stud/reflector blobs in cyan.
    for cx, cy, _ in detection.stud_blobs:
        cv2.circle(vis, (cx, cy), 5, (255, 255, 0), 2)

    label = (
        f"seg={segment_id}  rel_vis={frame_score:.3f}  "
        f"mark={detection.marking_method}  studs=heuristic({len(detection.stud_blobs)})"
    )
    cv2.rectangle(vis, (0, 0), (w, 28), (20, 20, 20), -1)
    cv2.putText(vis, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
    return vis


def save_flagged_samples(
    segments_df: pd.DataFrame,
    sample_images: dict[int, np.ndarray],
    out_dir: str | Path,
    flag_threshold: float = 0.35,
) -> list[Path]:
    """Write one annotated sample image for each flagged segment."""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    flagged = segments_df[segments_df["visibility_score"] < flag_threshold]
    for row in flagged.itertuples(index=False):
        seg_id = int(row.segment_id)
        img = sample_images.get(seg_id)
        if img is None:
            continue
        out_file = folder / f"rank{int(row.priority_rank):03d}_seg{seg_id:04d}.jpg"
        cv2.imwrite(str(out_file), img)
        saved.append(out_file)

    return saved
