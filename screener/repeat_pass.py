"""Repeat-pass route alignment and ranking stability analysis.

Aligns 2-3 drives of the same route by segment coordinates (nearest-neighbor
within `match_tolerance_m`), then computes pairwise Spearman rank correlation
and overlap of the worst K segments.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .gps import haversine_m


@dataclass
class PairwiseStability:
    """Pairwise repeat-pass stability metrics."""

    pass_a: str
    pass_b: str
    aligned_segments: int
    spearman_rho: float | None
    spearman_p: float | None
    worst_k: int
    worst_k_overlap: int
    worst_k_overlap_frac: float


def align_two_passes(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    match_tolerance_m: float = 50.0,
) -> pd.DataFrame:
    """Match each segment in `df_a` to its nearest unmatched segment in `df_b`."""
    used_b: set[int] = set()
    rows: list[dict[str, float | int]] = []

    for row_a in df_a.itertuples(index=False):
        best_idx: int | None = None
        best_dist = float("inf")
        for idx_b, row_b in df_b.iterrows():
            if int(idx_b) in used_b:
                continue
            dist = haversine_m(float(row_a.lat), float(row_a.lon), float(row_b.lat), float(row_b.lon))
            if dist <= match_tolerance_m and dist < best_dist:
                best_dist = dist
                best_idx = int(idx_b)

        if best_idx is not None:
            used_b.add(best_idx)
            row_b = df_b.loc[best_idx]
            rows.append(
                {
                    "segment_id_a": int(row_a.segment_id),
                    "segment_id_b": int(row_b["segment_id"]),
                    "lat": float(row_a.lat),
                    "lon": float(row_a.lon),
                    "score_a": float(row_a.visibility_score),
                    "score_b": float(row_b["visibility_score"]),
                    "match_dist_m": round(best_dist, 2),
                }
            )

    return pd.DataFrame(rows)


def compute_pairwise_stability(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    pass_a: str,
    pass_b: str,
    worst_k: int = 10,
    match_tolerance_m: float = 50.0,
) -> tuple[PairwiseStability, pd.DataFrame]:
    """Compute Spearman rho and worst-K overlap between two passes."""
    aligned = align_two_passes(df_a, df_b, match_tolerance_m=match_tolerance_m)
    n = len(aligned)
    if n == 0:
        return (
            PairwiseStability(
                pass_a=pass_a,
                pass_b=pass_b,
                aligned_segments=0,
                spearman_rho=None,
                spearman_p=None,
                worst_k=worst_k,
                worst_k_overlap=0,
                worst_k_overlap_frac=0.0,
            ),
            aligned,
        )

    k = min(worst_k, n)
    worst_a = set(aligned.nsmallest(k, "score_a")["segment_id_a"].astype(int))
    # Map worst_b back to segment_id_a so overlap compares the same physical stretches.
    worst_b = set(aligned.nsmallest(k, "score_b")["segment_id_a"].astype(int))
    overlap = len(worst_a & worst_b)

    if n >= 2:
        rho_val, p_val = spearmanr(aligned["score_a"], aligned["score_b"])
        rho = None if np.isnan(rho_val) else round(float(rho_val), 4)
        p = None if np.isnan(p_val) else round(float(p_val), 4)
    else:
        rho, p = None, None

    return (
        PairwiseStability(
            pass_a=pass_a,
            pass_b=pass_b,
            aligned_segments=n,
            spearman_rho=rho,
            spearman_p=p,
            worst_k=k,
            worst_k_overlap=overlap,
            worst_k_overlap_frac=round(overlap / max(1, k), 4),
        ),
        aligned,
    )


def compare_multiple_passes(
    passes: dict[str, pd.DataFrame],
    worst_k: int = 10,
    match_tolerance_m: float = 50.0,
) -> tuple[list[PairwiseStability], pd.DataFrame]:
    """Compare 2-3 passes and compute per-segment agreement against the first pass."""
    if not (2 <= len(passes) <= 3):
        raise ValueError(f"Expected 2 or 3 passes for comparison; got {len(passes)}.")

    names = list(passes.keys())
    pair_results: list[PairwiseStability] = []
    for name_a, name_b in combinations(names, 2):
        stats, _ = compute_pairwise_stability(
            passes[name_a],
            passes[name_b],
            pass_a=name_a,
            pass_b=name_b,
            worst_k=worst_k,
            match_tolerance_m=match_tolerance_m,
        )
        pair_results.append(stats)

    # Build per-segment agreement table anchored on the first (reference) pass.
    ref_name = names[0]
    ref_df = passes[ref_name].copy()
    score_cols: list[str] = [f"score_{ref_name}"]
    ref_df[score_cols[0]] = ref_df["visibility_score"].astype(float)

    for other_name in names[1:]:
        aligned = align_two_passes(ref_df, passes[other_name], match_tolerance_m=match_tolerance_m)
        mapping = dict(zip(aligned["segment_id_a"].astype(int), aligned["score_b"].astype(float)))
        col = f"score_{other_name}"
        ref_df[col] = ref_df["segment_id"].astype(int).map(mapping)
        score_cols.append(col)

    # Count how many passes matched each segment and compute score spread.
    ref_df["passes_matched"] = ref_df[score_cols].notna().sum(axis=1)
    ref_df["score_spread"] = (
        ref_df[score_cols].max(axis=1) - ref_df[score_cols].min(axis=1)
    ).round(4)

    # Compact human-readable pass_agreement string (e.g. "2/2 (spread=0.05)").
    total_passes = len(names)
    ref_df["pass_agreement"] = ref_df.apply(
        lambda r: (
            f"{int(r['passes_matched'])}/{total_passes} (spread={float(r['score_spread']):.2f})"
            if int(r["passes_matched"]) >= 2
            else f"{int(r['passes_matched'])}/{total_passes} (unmatched)"
        ),
        axis=1,
    )
    return pair_results, ref_df
