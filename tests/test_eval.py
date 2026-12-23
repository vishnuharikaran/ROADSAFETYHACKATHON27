"""Unit tests for Stage 7: evaluation against human_rank.csv.

NOTE: Fixtures created in `tmp_path` are unit-test inputs only and are not
saved to `outputs/results.md`.
"""

from __future__ import annotations

from pathlib import Path

from screener.evaluate import evaluate_against_human


def test_evaluate_against_human_perfect_agreement(tmp_path: Path) -> None:
    ranked = tmp_path / "ranked.csv"
    ranked.write_text(
        "segment_id,priority_rank,visibility_score\n"
        "0,1,0.12\n"
        "1,2,0.28\n"
        "2,3,0.55\n"
        "3,4,0.81\n",
        encoding="utf-8",
    )
    human = tmp_path / "human_rank.csv"
    human.write_text(
        "segment_id,human_rank\n"
        "0,1\n"
        "1,2\n"
        "2,3\n"
        "3,4\n",
        encoding="utf-8",
    )
    out_md = tmp_path / "results.md"

    metrics = evaluate_against_human(ranked, human, out_md=out_md, top_k_worst=2)
    assert metrics["matched_segments"] == 4
    assert metrics["spearman_rho"] == 1.0
    assert metrics["worst_k_overlap"] == 2
    assert out_md.is_file()
    content = out_md.read_text(encoding="utf-8")
    assert "1.0000" in content
    assert "2/2 (100.0%)" in content


def test_evaluate_against_human_insufficient_matches(tmp_path: Path) -> None:
    ranked = tmp_path / "ranked.csv"
    ranked.write_text("segment_id,priority_rank,visibility_score\n0,1,0.2\n", encoding="utf-8")
    human = tmp_path / "human_rank.csv"
    human.write_text("segment_id,human_rank\n99,1\n", encoding="utf-8")
    out_md = tmp_path / "results.md"

    metrics = evaluate_against_human(ranked, human, out_md=out_md)
    assert metrics["matched_segments"] == 0
    assert metrics["spearman_rho"] is None
    assert "not yet measured" in out_md.read_text(encoding="utf-8")
