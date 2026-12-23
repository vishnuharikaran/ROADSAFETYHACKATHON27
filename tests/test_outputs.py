"""Unit tests for Stage 6: ranked CSV, Folium map, flagged images, and end-to-end pipeline.

NOTE: The video created in this test is a tiny SYNTHETIC OpenCV clip used solely
to exercise the pipeline end-to-end without inventing real field results.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from screener.pipeline import run_screening_pipeline


def test_end_to_end_pipeline_on_synthetic_clip(tmp_path: Path) -> None:
    video_path = tmp_path / "synthetic_night.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (320, 200),
    )
    assert writer.isOpened()

    # Segment 0 (first 10 frames): dark road, no markings -> expected low score (flagged).
    for _ in range(10):
        frame = np.full((200, 320, 3), 25, dtype=np.uint8)
        writer.write(frame)

    # Segment 1 (next 10 frames): clear bright lane stripe inside ROI -> higher score.
    for _ in range(10):
        frame = np.full((200, 320, 3), 25, dtype=np.uint8)
        cv2.rectangle(frame, (150, 115), (166, 190), (245, 245, 245), -1)
        writer.write(frame)
    writer.release()

    # 20 frames @ 5 fps = 4 s. Move ~0.002 deg lat (~222 m) across 4 s -> 2+ segments.
    gps_path = tmp_path / "synthetic_track.csv"
    gps_path.write_text(
        "elapsed_s,lat,lon\n"
        "0.0,12.9700,77.5900\n"
        "2.0,12.9710,77.5900\n"
        "4.0,12.9720,77.5900\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    cfg = {
        "project": {"segment_length_m": 100.0},
        "video": {"sample_every_n_frames": 2, "resize_width": 320, "exposure_assumption": "synthetic test"},
        "gps": {"time_offset_seconds": 0.0, "max_sync_gap_seconds": 2.0, "interpolate": True},
        "detection": {"mode": "fallback", "roi_y_range": [0.55, 0.95]},
        "scoring": {"contrast_weight": 0.6, "continuity_weight": 0.4, "flag_threshold": 0.35},
        "outputs": {"output_dir": str(out_dir), "ranked_csv": "ranked.csv", "map_html": "map.html", "flagged_dir": "flagged"},
    }

    summary = run_screening_pipeline(video_path, gps_path, cfg)
    assert Path(summary["ranked_csv"]).is_file()
    assert Path(summary["map_html"]).is_file()
    assert summary["segments_flagged"] >= 1
    assert list(Path(summary["flagged_dir"]).glob("*.jpg"))

    df = pd.read_csv(summary["ranked_csv"])
    for col in ("segment_id", "lat", "lon", "visibility_score", "frames_used", "pass_agreement"):
        assert col in df.columns
    assert int(df.iloc[0]["priority_rank"]) == 1
