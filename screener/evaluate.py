"""Evaluation against user-supplied human rankings (`human_rank.csv`).

Joins the screener's ranked segment CSV with `human_rank.csv` on `segment_id`,
computes Spearman rank correlation (`scipy.stats.spearmanr`), and writes a
reproducible `results.md` containing only numbers computed from the inputs.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def evaluate_against_human(
    ranked_csv: str | Path,
    human_csv: str | Path,
    out_md: str | Path = "outputs/results.md",
    top_k_worst: int = 10,
) -> dict[str, object]:
    """Compare screener `priority_rank` against `human_rank.csv`.

    Expected columns:
    - `ranked_csv`: `segment_id`, `priority_rank`, `visibility_score`
    - `human_csv`: `segment_id`, `human_rank` (1 = worst / highest repair priority)
    """
    ranked_path = Path(ranked_csv)
    human_path = Path(human_csv)
    out_path = Path(out_md)

    ranked_df = pd.read_csv(ranked_path)
    human_df = pd.read_csv(human_path)

    for col in ("segment_id", "priority_rank", "visibility_score"):
        if col not in ranked_df.columns:
            raise ValueError(f"Missing column '{col}' in {ranked_path}")
    for col in ("segment_id", "human_rank"):
        if col not in human_df.columns:
            raise ValueError(f"Missing column '{col}' in {human_path}")

    merged = pd.merge(
        ranked_df[["segment_id", "priority_rank", "visibility_score"]],
        human_df[["segment_id", "human_rank"]],
        on="segment_id",
        how="inner",
    ).dropna(subset=["priority_rank", "human_rank"])

    n_matched = len(merged)
    rho: float | None = None
    p_val: float | None = None
    overlap = 0
    k = min(top_k_worst, n_matched)

    if n_matched >= 2:
        r_val, pv = spearmanr(merged["priority_rank"], merged["human_rank"])
        rho = None if np.isnan(r_val) else round(float(r_val), 4)
        p_val = None if np.isnan(pv) else round(float(pv), 4)

    if k > 0:
        screener_worst = set(merged.nsmallest(k, "priority_rank")["segment_id"].astype(int))
        human_worst = set(merged.nsmallest(k, "human_rank")["segment_id"].astype(int))
        overlap = len(screener_worst & human_worst)

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    rho_str = f"{rho:.4f}" if rho is not None else "not yet measured (need >= 2 matched segments)"
    p_str = f"{p_val:.4f}" if p_val is not None else "not yet measured"
    overlap_str = f"{overlap}/{k} ({overlap / k * 100:.1f}%)" if k > 0 else "not yet measured"

    lines = [
        "# Evaluation Results (Human Ranking Comparison)",
        "",
        f"- **Generated:** {ts}",
        f"- **Screener CSV:** `{ranked_path}`",
        f"- **Human CSV:** `{human_path}`",
        f"- **Matched segments:** {n_matched}",
        f"- **Spearman rank correlation (rho):** {rho_str}",
        f"- **Spearman p-value:** {p_str}",
        f"- **Worst-{k} overlap:** {overlap_str}",
        "",
        "> Note: These metrics compare relative repair-priority rankings only.",
        "> They do not measure physical retroreflectivity (mcd/lx/m^2) or IRC compliance.",
    ]

    if n_matched > 0:
        lines.extend(
            [
                "",
                "## Segment-by-Segment Comparison",
                "",
                "| segment_id | priority_rank | human_rank | visibility_score |",
                "|---:|---:|---:|---:|",
            ]
        )
        for row in merged.sort_values("human_rank").itertuples(index=False):
            lines.append(
                f"| {int(row.segment_id)} | {int(row.priority_rank)} | "
                f"{int(row.human_rank)} | {float(row.visibility_score):.4f} |"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "matched_segments": n_matched,
        "spearman_rho": rho,
        "spearman_p": p_val,
        "worst_k": k,
        "worst_k_overlap": overlap,
        "out_md": out_path,
    }
