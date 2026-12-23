"""End-to-end single-drive screening pipeline (Stages 2-6)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .detection import detect_frame, load_yolo_model
from .gps import assign_segments, load_gps_track, sync_frames_to_gps
from .outputs import (
    annotate_sample_frame,
    save_flagged_samples,
    write_priority_map,
    write_ranked_csv,
)
from .scoring import aggregate_segments, score_frame
from .video import iter_sampled_frames, sample_frame_timestamps


def run_screening_pipeline(
    video_path: Path,
    gps_path: Path,
    cfg: dict[str, Any],
    gps_offset_override: float | None = None,
    mode_override: str | None = None,
    output_dir_override: Path | None = None,
) -> dict[str, object]:
    """Run sync -> detect -> score -> aggregate -> write CSV, map, and flagged images."""
    project_cfg = cfg.get("project", {})
    video_cfg = cfg.get("video", {})
    gps_cfg = cfg.get("gps", {})
    det_cfg = dict(cfg.get("detection", {}))
    score_cfg = cfg.get("scoring", {})
    out_cfg = cfg.get("outputs", {})

    if mode_override is not None:
        det_cfg["mode"] = mode_override
    run_cfg = {**cfg, "detection": det_cfg}

    sample_n = int(video_cfg.get("sample_every_n_frames", 5))
    resize_width = video_cfg.get("resize_width", 960)
    exposure = str(video_cfg.get("exposure_assumption", "auto-exposure (uncalibrated)"))
    offset_s = (
        float(gps_offset_override)
        if gps_offset_override is not None
        else float(gps_cfg.get("time_offset_seconds", 0.0))
    )
    max_gap_s = float(gps_cfg.get("max_sync_gap_seconds", 2.0))
    interpolate = bool(gps_cfg.get("interpolate", True))
    seg_len_m = float(project_cfg.get("segment_length_m", 100.0))
    flag_threshold = float(score_cfg.get("flag_threshold", 0.35))

    output_dir = Path(output_dir_override or out_cfg.get("output_dir", "outputs"))
    ranked_csv_path = output_dir / str(out_cfg.get("ranked_csv", "ranked_segments.csv"))
    map_html_path = output_dir / str(out_cfg.get("map_html", "priority_map.html"))
    flagged_dir = output_dir / str(out_cfg.get("flagged_dir", "flagged_samples"))

    # Stage 2: sync timestamps and assign 100 m segments.
    timestamps = sample_frame_timestamps(video_path, sample_every_n_frames=sample_n)
    track = load_gps_track(gps_path)
    synced = sync_frames_to_gps(
        timestamps,
        track,
        time_offset_seconds=offset_s,
        max_sync_gap_seconds=max_gap_s,
        interpolate=interpolate,
    )
    segmented = assign_segments(synced, segment_length_m=seg_len_m)
    lookup = segmented.set_index("frame_idx")

    # Stage 3: load YOLO once if requested.
    yolo_model = None
    if str(det_cfg.get("mode", "fallback")).lower() == "yolo":
        yolo_model = load_yolo_model(det_cfg.get("yolo_weights", "models/ceymo_yolo.pt"))

    # Stage 3-4: detect and score each sampled frame; keep worst frame per segment for snapshots.
    frame_rows: list[dict[str, object]] = []
    worst_frame_score: dict[int, float] = {}
    sample_images: dict[int, np.ndarray] = {}

    for frame_idx, _, frame_bgr in iter_sampled_frames(
        video_path,
        sample_every_n_frames=sample_n,
        resize_width=resize_width,
    ):
        if frame_idx not in lookup.index:
            continue
        gps_row = lookup.loc[frame_idx]
        if not bool(gps_row["gps_matched"]) or pd.isna(gps_row["segment_id"]):
            continue

        seg_id = int(gps_row["segment_id"])
        det = detect_frame(frame_bgr, run_cfg, yolo_model=yolo_model)
        sc = score_frame(
            frame_bgr,
            det,
            contrast_weight=float(score_cfg.get("contrast_weight", 0.6)),
            continuity_weight=float(score_cfg.get("continuity_weight", 0.4)),
            exposure_assumption=exposure,
        )

        frame_rows.append(
            {
                "frame_idx": frame_idx,
                "segment_id": seg_id,
                "lat": float(gps_row["lat"]),
                "lon": float(gps_row["lon"]),
                "marking_found": sc.marking_found,
                "contrast_score": sc.contrast_score,
                "continuity_score": sc.continuity_score,
                "visibility_score": sc.visibility_score,
                "stud_count": sc.stud_count,
                "marking_method": sc.marking_method,
                "stud_method": sc.stud_method,
                "exposure_assumption": sc.exposure_assumption,
            }
        )

        if seg_id not in worst_frame_score or sc.visibility_score < worst_frame_score[seg_id]:
            worst_frame_score[seg_id] = sc.visibility_score
            sample_images[seg_id] = annotate_sample_frame(frame_bgr, det, seg_id, sc.visibility_score)

    frame_df = pd.DataFrame(frame_rows)
    segments_df = aggregate_segments(frame_df)

    # Stage 6: write ranked CSV, folium map, and flagged segment snapshots.
    csv_out = write_ranked_csv(segments_df, ranked_csv_path)
    map_out = write_priority_map(segments_df, map_html_path, flag_threshold=flag_threshold)
    saved_imgs = save_flagged_samples(
        segments_df,
        sample_images,
        flagged_dir,
        flag_threshold=flag_threshold,
    )

    return {
        "frames_scored": len(frame_df),
        "segments_total": len(segments_df),
        "segments_flagged": len(saved_imgs),
        "ranked_csv": csv_out,
        "map_html": map_out,
        "flagged_dir": flagged_dir,
        "exposure_assumption": exposure,
    }
