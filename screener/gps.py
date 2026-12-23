"""GPS track loading, timestamp synchronization, and 100 m segmentation."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in meters between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_M * c


def _parse_iso_timestamp(value: str) -> float:
    """Parse an ISO-8601 timestamp string into UTC epoch seconds."""
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _strip_ns(tag: str) -> str:
    """Strip XML namespace prefix from an ElementTree tag."""
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def load_gpx_track(path: Path) -> pd.DataFrame:
    """Load track points from a GPX file into a sorted DataFrame.

    Columns: `elapsed_s` (seconds from first GPS fix), `epoch_s`, `lat`, `lon`.
    """
    tree = ET.parse(path)
    root = tree.getroot()

    rows: list[dict[str, float]] = []
    for elem in root.iter():
        if _strip_ns(elem.tag) != "trkpt":
            continue
        lat = float(elem.attrib["lat"])
        lon = float(elem.attrib["lon"])
        time_text: str | None = None
        for child in elem:
            if _strip_ns(child.tag) == "time" and child.text:
                time_text = child.text
                break
        if time_text is None:
            raise ValueError(f"GPX trackpoint missing <time> element in {path}")
        rows.append({"epoch_s": _parse_iso_timestamp(time_text), "lat": lat, "lon": lon})

    if not rows:
        raise ValueError(f"No <trkpt> elements found in GPX file: {path}")

    df = pd.DataFrame(rows).sort_values("epoch_s").reset_index(drop=True)
    df["elapsed_s"] = df["epoch_s"] - df["epoch_s"].iloc[0]
    return df[["elapsed_s", "epoch_s", "lat", "lon"]]


def load_csv_track(path: Path) -> pd.DataFrame:
    """Load track points from a CSV file into a sorted DataFrame.

    Accepts latitude column (`lat` or `latitude`), longitude column
    (`lon`, `lng`, or `longitude`), and a time column (`elapsed_s`, `time`,
    or `timestamp` as numeric seconds or ISO-8601 strings).
    """
    raw = pd.read_csv(path)
    col_map = {c.strip().lower(): c for c in raw.columns}

    lat_col = col_map.get("lat") or col_map.get("latitude")
    lon_col = col_map.get("lon") or col_map.get("lng") or col_map.get("longitude")
    if not lat_col or not lon_col:
        raise ValueError(
            f"CSV GPS track must contain lat/lon columns. Found: {list(raw.columns)}"
        )

    time_col = (
        col_map.get("elapsed_s")
        or col_map.get("timestamp")
        or col_map.get("time")
    )
    if not time_col:
        raise ValueError(
            f"CSV GPS track must contain elapsed_s, timestamp, or time column. Found: {list(raw.columns)}"
        )

    lat_vals = pd.to_numeric(raw[lat_col], errors="raise").to_numpy(dtype=float)
    lon_vals = pd.to_numeric(raw[lon_col], errors="raise").to_numpy(dtype=float)

    series = raw[time_col]
    numeric_times = pd.to_numeric(series, errors="coerce")
    if numeric_times.notna().all():
        t_vals = numeric_times.to_numpy(dtype=float)
        epoch_vals = t_vals
    else:
        epoch_vals = np.array([_parse_iso_timestamp(str(v)) for v in series], dtype=float)
        t_vals = epoch_vals

    df = (
        pd.DataFrame({"raw_t": t_vals, "epoch_s": epoch_vals, "lat": lat_vals, "lon": lon_vals})
        .sort_values("raw_t")
        .reset_index(drop=True)
    )
    df["elapsed_s"] = df["raw_t"] - df["raw_t"].iloc[0]
    return df[["elapsed_s", "epoch_s", "lat", "lon"]]


def load_gps_track(path: str | Path) -> pd.DataFrame:
    """Load a GPX or CSV GPS track based on file extension."""
    track_path = Path(path)
    if not track_path.is_file():
        raise FileNotFoundError(f"GPS track file not found: {track_path}")

    suffix = track_path.suffix.lower()
    if suffix == ".gpx":
        return load_gpx_track(track_path)
    if suffix == ".csv":
        return load_csv_track(track_path)
    raise ValueError(f"Unsupported GPS track format '{suffix}'. Use .gpx or .csv.")


def sync_frames_to_gps(
    frames: list[tuple[int, float]],
    track_df: pd.DataFrame,
    time_offset_seconds: float = 0.0,
    max_sync_gap_seconds: float = 2.0,
    interpolate: bool = True,
) -> pd.DataFrame:
    """Assign lat/lon to each sampled frame by matching timestamps.

    Sign convention:
        `gps_timeline_s = track_df['elapsed_s'] + time_offset_seconds`
        Positive `time_offset_seconds` shifts GPS fixes later on the video
        timeline; negative values shift them earlier.
    """
    if track_df.empty:
        raise ValueError("GPS track is empty.")

    gps_t = track_df["elapsed_s"].to_numpy(dtype=float) + float(time_offset_seconds)
    gps_lat = track_df["lat"].to_numpy(dtype=float)
    gps_lon = track_df["lon"].to_numpy(dtype=float)

    records: list[dict[str, float | int | bool | None]] = []
    for frame_idx, frame_time_s in frames:
        insert = int(np.searchsorted(gps_t, frame_time_s))

        # Distance to nearest bracketing GPS fix.
        candidates = []
        if insert < len(gps_t):
            candidates.append(insert)
        if insert > 0:
            candidates.append(insert - 1)
        nearest_idx = min(candidates, key=lambda i: abs(gps_t[i] - frame_time_s))
        nearest_gap = abs(float(gps_t[nearest_idx] - frame_time_s))

        if nearest_gap > max_sync_gap_seconds:
            records.append(
                {
                    "frame_idx": frame_idx,
                    "frame_time_s": round(float(frame_time_s), 3),
                    "lat": np.nan,
                    "lon": np.nan,
                    "gps_gap_s": round(nearest_gap, 3),
                    "gps_matched": False,
                }
            )
            continue

        if interpolate and 0 < insert < len(gps_t):
            t0, t1 = gps_t[insert - 1], gps_t[insert]
            span = t1 - t0
            if span > 0:
                alpha = (frame_time_s - t0) / span
                lat = float(gps_lat[insert - 1] + alpha * (gps_lat[insert] - gps_lat[insert - 1]))
                lon = float(gps_lon[insert - 1] + alpha * (gps_lon[insert] - gps_lon[insert - 1]))
            else:
                lat, lon = float(gps_lat[nearest_idx]), float(gps_lon[nearest_idx])
        else:
            lat, lon = float(gps_lat[nearest_idx]), float(gps_lon[nearest_idx])

        records.append(
            {
                "frame_idx": frame_idx,
                "frame_time_s": round(float(frame_time_s), 3),
                "lat": lat,
                "lon": lon,
                "gps_gap_s": round(nearest_gap, 3),
                "gps_matched": True,
            }
        )

    return pd.DataFrame(records)


def assign_segments(
    frames_df: pd.DataFrame,
    segment_length_m: float = 100.0,
) -> pd.DataFrame:
    """Group matched frames into fixed-length road segments along the route.

    Cumulative distance is summed using haversine distance between consecutive
    matched frames. Unmatched frames receive `segment_id = <NA>`.
    """
    if segment_length_m <= 0:
        raise ValueError("segment_length_m must be positive.")

    out = frames_df.copy()
    cum_dist = np.full(len(out), np.nan, dtype=float)
    seg_ids: list[int | None] = [None] * len(out)

    total_m = 0.0
    prev_coord: tuple[float, float] | None = None

    for row_pos, row in enumerate(out.itertuples(index=False)):
        if not bool(row.gps_matched) or pd.isna(row.lat) or pd.isna(row.lon):
            continue
        coord = (float(row.lat), float(row.lon))
        if prev_coord is not None:
            total_m += haversine_m(prev_coord[0], prev_coord[1], coord[0], coord[1])
        prev_coord = coord
        cum_dist[row_pos] = total_m
        seg_ids[row_pos] = int(math.floor(total_m / segment_length_m))

    out["cum_dist_m"] = np.round(cum_dist, 2)
    out["segment_id"] = pd.Series(seg_ids, dtype="Int64")
    return out
