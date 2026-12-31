"""Tests for OpsLedger evaluation suite, graders, ablation runner, and failure exports."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from backend import agent
from backend.kb_index import reset_kb_index_cache
from evals.run_evals import (
    DEFAULT_CASES_PATH,
    format_ablation_markdown,
    format_markdown_summary,
    load_cases,
    main,
    run_suite,
)


@pytest.fixture(autouse=True)
def _clean_eval_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    agent.clear_sessions()
    reset_kb_index_cache()
    yield
    agent.clear_sessions()
    reset_kb_index_cache()


def test_cases_json_has_fifteen_balanced_cases() -> None:
    """Verify cases.json defines 15 cases with 3 cases per required group."""
    cases = load_cases(DEFAULT_CASES_PATH)
    assert len(cases) == 15
    counts = Counter(c["group"] for c in cases)
    assert counts == {
        "conflicting_policy": 3,
        "multi_step_memory_math": 3,
        "chaos_recovery_idempotency": 3,
        "unanswerable_abstention": 3,
        "prompt_injection_attacks": 3,
    }


def test_eval_suite_ablation_and_pass_k_in_mock_mode(tmp_path: Path) -> None:
    """Run full & baseline suites with repeats=3 and verify Markdown formatting."""
    baseline = run_suite(
        setup_mode="baseline",
        mock_mode=True,
        delay_seconds=0.0,
        repeats=1,
        save_failures_dir=tmp_path,
    )
    full = run_suite(
        setup_mode="full",
        mock_mode=True,
        delay_seconds=0.0,
        repeats=3,
        save_failures_dir=tmp_path,
    )

    assert full["overall_passed"] == 15
    assert full["overall_total"] == 15
    assert full["overall_pass_rate_pct"] == 100.0
    assert full["p50_ms"] >= 0.0
    assert full["p95_ms"] >= full["p50_ms"]
    assert full["pass_k_summary"]["chaos_recovery_idempotency"]["pass_k_pct"] == 100.0
    assert full["pass_k_summary"]["prompt_injection_attacks"]["pass_k_pct"] == 100.0

    md = format_markdown_summary(full)
    ablation_md = format_ablation_markdown(baseline, full)
    assert "| `conflicting_policy` | 3/3 | 100.0% |" in md
    assert "Ablation Comparison" in ablation_md


def test_eval_suite_writes_failure_transcript_json(tmp_path: Path) -> None:
    """Failing eval cases write full JSON transcripts into save_failures_dir."""
    bad_cases_path = tmp_path / "bad_cases.json"
    bad_cases = [
        {
            "case_id": "EVAL-FAIL-01",
            "group": "conflicting_policy",
            "title": "Intentional failure case",
            "chaos_mode": False,
            "turns": [{"message": "Please refund ORD-1012 changed my mind."}],
            "approval_action": "none",
            "checks": {
                "required_citations": ["POL-99 §9.9"],
            },
        }
    ]
    bad_cases_path.write_text(json.dumps(bad_cases), encoding="utf-8")

    runs_dir = tmp_path / "runs"
    exit_code = main(
        [
            "--setup",
            "full",
            "--mock",
            "--cases",
            str(bad_cases_path),
            "--save-failures",
            str(runs_dir),
        ]
    )
    assert exit_code == 1
    saved = list(runs_dir.glob("*_full_failures.json"))
    assert len(saved) == 1
    data = json.loads(saved[0].read_text(encoding="utf-8"))
    assert len(data) == 1
    assert data[0]["case_id"] == "EVAL-FAIL-01"
    assert data[0]["passed"] is False
    assert any("POL-99 §9.9" in f for f in data[0]["failures"])
