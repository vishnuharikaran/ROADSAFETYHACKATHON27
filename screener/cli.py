"""Command-line interface for Night Road Visibility Screener."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from . import __version__
from .config import DEFAULT_CONFIG_PATH, load_config
from .evaluate import evaluate_against_human
from .gps import assign_segments, load_gps_track, sync_frames_to_gps
from .pipeline import run_screening_pipeline
from .repeat_pass import compare_multiple_passes
from .video import get_video_metadata, sample_frame_timestamps


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level argument parser for `python -m screener`."""
    parser = argparse.ArgumentParser(
        prog="python -m screener",
        description=(
            "Night Road Visibility Screener: score relative visibility of lane "
            "markings and road studs from night video + GPS, and rank 100 m "
            "segments by repair priority."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration file (default: config.yaml).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # Stage 1: inspect loaded configuration and project status.
    subparsers.add_parser(
        "info",
        help="Show project metadata, active config, and stage status.",
    )

    # Stage 2: sync video frame timestamps with GPS and group into 100 m segments.
    sync_parser = subparsers.add_parser(
        "sync",
        help="Sync sampled video frames to a GPX/CSV track and assign 100 m segments (Stage 2).",
    )
    sync_parser.add_argument("--video", type=Path, required=True, help="Input night video file.")
    sync_parser.add_argument("--gps", type=Path, required=True, help="Input GPX or CSV GPS track.")
    sync_parser.add_argument(
        "--gps-offset",
        type=float,
        default=None,
        help="Override GPS timestamp offset in seconds.",
    )
    sync_parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/synced_frames.csv"),
        help="Output CSV path for synced frame table.",
    )

    # Stage 2-6: single-drive screening pipeline (implemented in later stages).
    run_parser = subparsers.add_parser(
        "run",
        help="Process a night drive video + GPS track (Stages 2-6).",
    )
    run_parser.add_argument("--video", type=Path, required=True, help="Input night video file.")
    run_parser.add_argument("--gps", type=Path, required=True, help="Input GPX or CSV GPS track.")
    run_parser.add_argument(
        "--gps-offset",
        type=float,
        default=None,
        help="Override GPS timestamp offset in seconds.",
    )
    run_parser.add_argument(
        "--mode",
        choices=("yolo", "fallback"),
        default=None,
        help="Override detection mode from config.yaml.",
    )
    run_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory from config.yaml.",
    )

    # Stage 5: repeat-pass stability analysis.
    compare_parser = subparsers.add_parser(
        "compare",
        help="Compare 2-3 repeat-pass ranked CSVs (Stage 5).",
    )
    compare_parser.add_argument(
        "--inputs",
        type=Path,
        nargs="+",
        required=True,
        help="Two or three ranked segment CSV files for the same route.",
    )

    # Stage 7: evaluation against human rankings.
    eval_parser = subparsers.add_parser(
        "eval",
        help="Compare ranked segments against human_rank.csv (Stage 7).",
    )
    eval_parser.add_argument("--ranked", type=Path, required=True, help="Screener ranked CSV.")
    eval_parser.add_argument("--human", type=Path, required=True, help="human_rank.csv file.")
    eval_parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/results.md"),
        help="Path to write evaluation markdown summary.",
    )

    return parser


def _cmd_info(config_path: Path) -> int:
    cfg = load_config(config_path)
    project = cfg.get("project", {})
    video = cfg.get("video", {})
    gps = cfg.get("gps", {})
    detection = cfg.get("detection", {})

    print(f"{project.get('name', 'Night Road Visibility Screener')} v{__version__}")
    print(f"Config: {config_path}")
    print(f"Segment length: {project.get('segment_length_m', 100.0)} m")
    print(f"Sample every N frames: {video.get('sample_every_n_frames', 5)}")
    print(f"Exposure assumption: {video.get('exposure_assumption', 'unspecified')}")
    print(f"GPS offset: {gps.get('time_offset_seconds', 0.0)} s")
    print(f"Detection mode: {detection.get('mode', 'fallback')}")
    print("Stage status: Stages 1-7 ready (full code pipeline); Stage 8 (final README) pending.")
    return 0


def _cmd_sync(
    config_path: Path,
    video_path: Path,
    gps_path: Path,
    gps_offset_override: float | None,
    out_path: Path,
) -> int:
    cfg = load_config(config_path)
    project_cfg = cfg.get("project", {})
    video_cfg = cfg.get("video", {})
    gps_cfg = cfg.get("gps", {})

    sample_n = int(video_cfg.get("sample_every_n_frames", 5))
    offset_s = (
        float(gps_offset_override)
        if gps_offset_override is not None
        else float(gps_cfg.get("time_offset_seconds", 0.0))
    )
    max_gap_s = float(gps_cfg.get("max_sync_gap_seconds", 2.0))
    interpolate = bool(gps_cfg.get("interpolate", True))
    seg_len_m = float(project_cfg.get("segment_length_m", 100.0))

    meta = get_video_metadata(video_path)
    frames = sample_frame_timestamps(video_path, sample_every_n_frames=sample_n)
    track = load_gps_track(gps_path)
    synced = sync_frames_to_gps(
        frames,
        track,
        time_offset_seconds=offset_s,
        max_sync_gap_seconds=max_gap_s,
        interpolate=interpolate,
    )
    segmented = assign_segments(synced, segment_length_m=seg_len_m)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    segmented.to_csv(out_path, index=False)

    matched = int(segmented["gps_matched"].sum())
    n_segments = int(segmented["segment_id"].dropna().nunique())
    print(f"Video: {video_path} ({meta['duration_s']:.1f}s @ {meta['fps']:.2f} fps)")
    print(f"GPS fixes: {len(track)} | offset: {offset_s:+.2f}s | max gap: {max_gap_s:.2f}s")
    print(f"Sampled frames: {len(segmented)} | matched: {matched} | segments ({seg_len_m:.0f} m): {n_segments}")
    print(f"Wrote: {out_path}")
    return 0


def _cmd_compare(config_path: Path, input_paths: list[Path]) -> int:
    import pandas as pd

    if not (2 <= len(input_paths) <= 3):
        raise ValueError(f"Provide 2 or 3 ranked CSV files to compare; got {len(input_paths)}.")

    cfg = load_config(config_path)
    rp_cfg = cfg.get("repeat_pass", {})
    worst_k = int(rp_cfg.get("top_k_worst", 10))
    tolerance_m = float(rp_cfg.get("match_tolerance_m", 50.0))

    passes = {p.stem: pd.read_csv(p) for p in input_paths}
    pairs, summary = compare_multiple_passes(passes, worst_k=worst_k, match_tolerance_m=tolerance_m)

    for st in pairs:
        rho_txt = f"{st.spearman_rho:.4f}" if st.spearman_rho is not None else "n/a"
        print(
            f"{st.pass_a} vs {st.pass_b}: aligned={st.aligned_segments}, "
            f"Spearman rho={rho_txt}, "
            f"worst-{st.worst_k} overlap={st.worst_k_overlap}/{st.worst_k} "
            f"({st.worst_k_overlap_frac * 100:.1f}%)"
        )

    out_path = Path(cfg.get("outputs", {}).get("output_dir", "outputs")) / "repeat_pass_summary.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_path, index=False)
    print(f"Wrote: {out_path}")
    return 0


def _cmd_run(
    config_path: Path,
    video_path: Path,
    gps_path: Path,
    gps_offset_override: float | None,
    mode_override: str | None,
    output_dir_override: Path | None,
) -> int:
    cfg = load_config(config_path)
    summary = run_screening_pipeline(
        video_path=video_path,
        gps_path=gps_path,
        cfg=cfg,
        gps_offset_override=gps_offset_override,
        mode_override=mode_override,
        output_dir_override=output_dir_override,
    )
    print(f"Frames scored: {summary['frames_scored']}")
    print(f"Segments total: {summary['segments_total']} | flagged images saved: {summary['segments_flagged']}")
    print(f"Exposure assumption: {summary['exposure_assumption']}")
    print(f"Ranked CSV: {summary['ranked_csv']}")
    print(f"Priority map: {summary['map_html']}")
    print(f"Flagged samples: {summary['flagged_dir']}")
    return 0


def _cmd_eval(config_path: Path, ranked_path: Path, human_path: Path, out_path: Path) -> int:
    cfg = load_config(config_path)
    worst_k = int(cfg.get("repeat_pass", {}).get("top_k_worst", 10))
    res = evaluate_against_human(ranked_path, human_path, out_md=out_path, top_k_worst=worst_k)
    rho_txt = f"{res['spearman_rho']:.4f}" if res["spearman_rho"] is not None else "not yet measured"
    print(f"Matched segments: {res['matched_segments']}")
    print(f"Spearman rho: {rho_txt}")
    print(f"Worst-{res['worst_k']} overlap: {res['worst_k_overlap']}/{res['worst_k']}")
    print(f"Wrote: {res['out_md']}")
    return 0


def _not_implemented(command: str, stage: str) -> int:
    print(f"Command '{command}' is scheduled for {stage} and is not yet implemented.")
    return 2


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the `python -m screener` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        return _cmd_info(args.config)
    if args.command == "sync":
        return _cmd_sync(args.config, args.video, args.gps, args.gps_offset, args.out)
    if args.command == "run":
        return _cmd_run(
            args.config,
            args.video,
            args.gps,
            args.gps_offset,
            args.mode,
            args.output_dir,
        )
    if args.command == "compare":
        return _cmd_compare(args.config, args.inputs)
    if args.command == "eval":
        return _cmd_eval(args.config, args.ranked, args.human, args.out)

    parser.print_help()
    return 1
