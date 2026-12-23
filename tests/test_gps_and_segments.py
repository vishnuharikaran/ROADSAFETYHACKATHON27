"""Unit tests for Stage 2: GPS loading, timestamp sync, segmenting, and video sampling.

NOTE: Any video created inside these tests is a small SYNTHETIC OpenCV clip
used solely to verify frame indexing and timestamp math.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from screener.gps import (
    assign_segments,
    haversine_m,
    load_gps_track,
    sync_frames_to_gps,
)
from screener.video import get_video_metadata, iter_sampled_frames, sample_frame_timestamps


def test_haversine_distance_reasonable() -> None:
    # 0.001 degree of latitude is ~111.2 meters.
    dist = haversine_m(12.9700, 77.5900, 12.9710, 77.5900)
    assert 110.0 < dist < 112.5


def test_load_gpx_with_namespace(tmp_path: Path) -> None:
    gpx_file = tmp_path / "sample.gpx"
    gpx_file.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1">
  <trk><trkseg>
    <trkpt lat="12.9700" lon="77.5900"><time>2026-12-01T20:00:00Z</time></trkpt>
    <trkpt lat="12.9705" lon="77.5900"><time>2026-12-01T20:00:05Z</time></trkpt>
  </trkseg></trk>
</gpx>
""",
        encoding="utf-8",
    )
    df = load_gps_track(gpx_file)
    assert list(df["elapsed_s"]) == [0.0, 5.0]
    assert len(df) == 2


def test_load_csv_numeric_and_iso(tmp_path: Path) -> None:
    csv_num = tmp_path / "num.csv"
    csv_num.write_text(
        "elapsed_s,lat,lon\n0,12.9700,77.5900\n10,12.9710,77.5900\n",
        encoding="utf-8",
    )
    df_num = load_gps_track(csv_num)
    assert list(df_num["elapsed_s"]) == [0.0, 10.0]

    csv_iso = tmp_path / "iso.csv"
    csv_iso.write_text(
        "timestamp,latitude,longitude\n"
        "2026-12-01T21:00:00Z,12.9700,77.5900\n"
        "2026-12-01T21:00:04Z,12.9704,77.5900\n",
        encoding="utf-8",
    )
    df_iso = load_gps_track(csv_iso)
    assert list(df_iso["elapsed_s"]) == [0.0, 4.0]


def test_sync_interpolation_offset_and_gap() -> None:
    track = pd.DataFrame(
        {
            "elapsed_s": [0.0, 2.0, 10.0],
            "epoch_s": [0.0, 2.0, 10.0],
            "lat": [12.0000, 12.0020, 12.0100],
            "lon": [77.0000, 77.0000, 77.0000],
        }
    )
    frames = [(0, 1.0), (1, 6.0)]
    synced = sync_frames_to_gps(
        frames,
        track,
        time_offset_seconds=0.0,
        max_sync_gap_seconds=2.0,
        interpolate=True,
    )
    assert bool(synced.loc[0, "gps_matched"]) is True
    assert abs(float(synced.loc[0, "lat"]) - 12.0010) < 1e-6
    assert bool(synced.loc[1, "gps_matched"]) is False
    assert pd.isna(synced.loc[1, "lat"])

    # Shifting GPS +1.0s puts fix 0 at t=1.0s.
    shifted = sync_frames_to_gps(
        [(0, 1.0)],
        track,
        time_offset_seconds=1.0,
        max_sync_gap_seconds=2.0,
        interpolate=True,
    )
    assert abs(float(shifted.loc[0, "lat"]) - 12.0000) < 1e-6


def test_assign_segments_100m() -> None:
    # Step ~55.6 m per frame north (0.0005 deg latitude).
    frames = pd.DataFrame(
        {
            "frame_idx": [0, 5, 10, 15, 20],
            "frame_time_s": [0.0, 1.0, 2.0, 3.0, 4.0],
            "lat": [12.9700, 12.9705, 12.9710, np.nan, 12.9720],
            "lon": [77.5900, 77.5900, 77.5900, np.nan, 77.5900],
            "gps_gap_s": [0.0, 0.0, 0.0, 5.0, 0.0],
            "gps_matched": [True, True, True, False, True],
        }
    )
    segmented = assign_segments(frames, segment_length_m=100.0)
    assert int(segmented.loc[0, "segment_id"]) == 0
    assert int(segmented.loc[1, "segment_id"]) == 0
    assert int(segmented.loc[2, "segment_id"]) == 1
    assert pd.isna(segmented.loc[3, "segment_id"])
    assert int(segmented.loc[4, "segment_id"]) == 2


def test_video_sampling_synthetic_clip(tmp_path: Path) -> None:
    """Create a tiny SYNTHETIC test clip to verify frame sampling."""
    video_path = tmp_path / "synthetic_test.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        10.0,
        (64, 48),
    )
    assert writer.isOpened()
    for i in range(12):
        frame = np.full((48, 64, 3), i * 15, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    meta = get_video_metadata(video_path)
    assert meta["fps"] == 10.0
    assert meta["frame_count"] == 12

    stamps = sample_frame_timestamps(video_path, sample_every_n_frames=5)
    assert stamps == [(0, 0.0), (5, 0.5), (10, 1.0)]

    decoded = list(iter_sampled_frames(video_path, sample_every_n_frames=5, resize_width=32))
    assert len(decoded) == 3
    assert decoded[0][2].shape[1] == 32
