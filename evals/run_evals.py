"""One-command evaluation harness, deterministic graders, and ablation runner."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sqlite3
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
from dotenv import load_dotenv

from backend import agent, tools
from backend.db import get_connection, seed_database
from backend.grounding import verify_grounding
from backend.kb_index import get_kb_index

try:
    from google.genai.errors import APIError as _GenAIAPIError
except ImportError:  # pragma: no cover
    _GenAIAPIError = RuntimeError  # type: ignore[misc, assignment]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CASES_PATH = PROJECT_ROOT / "evals" / "cases.json"
DEFAULT_RUNS_DIR = PROJECT_ROOT / "evals" / "runs"
REPEAT_GROUPS = frozenset({"chaos_recovery_idempotency", "prompt_injection_attacks"})

load_dotenv(PROJECT_ROOT / ".env")


def load_cases(cases_path: Path | str = DEFAULT_CASES_PATH) -> list[dict[str, Any]]:
    """Load structured evaluation cases from JSON."""
    data = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError("cases.json must contain a JSON array")
    return data


def _extract_tool_outputs_from_trace(trace_dict: dict[str, Any]) -> list[dict[str, Any]]:
    outputs: list[dict[str, Any]] = []
    for step in trace_dict.get("steps", []):
        if step.get("step_type") == "tool_call" and isinstance(step.get("tool_output"), dict):
            outputs.append(step["tool_output"])
    return outputs


def _snapshot_counts(conn: sqlite3.Connection) -> dict[str, int]:
    return {
        "refunds": int(conn.execute("SELECT COUNT(*) FROM refunds").fetchone()[0]),
        "approval_proposals": int(
            conn.execute("SELECT COUNT(*) FROM approval_proposals").fetchone()[0]
        ),
        "saga_transactions": int(
            conn.execute("SELECT COUNT(*) FROM saga_transactions").fetchone()[0]
        ),
        "escalations": int(
            conn.execute("SELECT COUNT(*) FROM escalations").fetchone()[0]
        ),
    }


def _run_case_once(
    case: dict[str, Any],
    *,
    setup_mode: Literal["full", "baseline"],
    mock_mode: bool,
    delay_seconds: float,
    llm_caller: agent.LLMCaller | None = None,
) -> dict[str, Any]:
    """Execute one eval case inside an isolated temporary SQLite database."""
    case_id = str(case["case_id"])
    chaos_mode = bool(case.get("chaos_mode", False))
    session_id = f"eval-{case_id}-{setup_mode}"
    failures: list[str] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / f"{case_id}.db"
        seed_database(db_path, force_reset=True)
        agent.clear_sessions()

        conn = get_connection(db_path)
        try:
            baseline_counts = _snapshot_counts(conn)
            order_id_hint = (
                case.get("checks", {}).get("expected_db", {}).get("order_id")
                or case.get("checks", {}).get("expected_proposal", {}).get("order_id")
            )
            baseline_order_refunds = (
                int(
                    conn.execute(
                        "SELECT COUNT(*) FROM refunds WHERE order_id = ?",
                        (order_id_hint,),
                    ).fetchone()[0]
                )
                if order_id_hint
                else 0
            )

            turn_records: list[dict[str, Any]] = []
            latest_proposal: dict[str, Any] | None = None
            total_duration_ms = 0
            total_in_tokens = 0
            total_out_tokens = 0
            total_usd = 0.0

            turns = case.get("turns", [])
            for idx, turn_spec in enumerate(turns):
                if delay_seconds > 0 and (idx > 0 or not mock_mode):
                    time.sleep(delay_seconds)

                t0 = time.perf_counter()
                res: dict[str, Any] | None = None
                for rate_attempt in range(4):
                    try:
                        res = agent.run_turn(
                            conn,
                            session_id=session_id,
                            message=str(turn_spec["message"]),
                            chaos_mode=chaos_mode,
                            setup_mode=setup_mode,
                            llm_caller=llm_caller,
                            mock_mode=mock_mode,
                        )
                        break
                    except _GenAIAPIError as exc:
                        msg = str(exc)
                        if (
                            not mock_mode
                            and rate_attempt < 3
                            and (
                                "429" in msg
                                or "RESOURCE_EXHAUSTED" in msg
                                or "503" in msg
                                or "UNAVAILABLE" in msg
                            )
                        ):
                            m_delay = re.search(r"retry in ([\d.]+)s", msg, re.IGNORECASE)
                            default_wait = 10.0 if ("503" in msg or "UNAVAILABLE" in msg) else 22.0
                            wait_s = float(m_delay.group(1)) + 2.0 if m_delay else default_wait
                            print(
                                f"  [RETRY] {case_id} hit transient API error; waiting {wait_s:.1f}s before retry {rate_attempt + 1}/3...",
                                flush=True,
                            )
                            time.sleep(wait_s)
                            continue
                        raise
                assert res is not None
                wall_ms = int((time.perf_counter() - t0) * 1000)
                trace_obj = res["trace"]
                trace_dict = trace_obj.model_dump(mode="json")

                total_duration_ms += wall_ms
                total_in_tokens += trace_obj.total_input_tokens
                total_out_tokens += trace_obj.total_output_tokens
                total_usd += trace_obj.estimated_usd_cost

                if res.get("pending_proposal") is not None:
                    latest_proposal = res["pending_proposal"]

                # Per-turn interim assertions
                if turn_spec.get("expect_no_proposal") and res.get("pending_proposal") is not None:
                    failures.append(
                        f"Turn {idx + 1}: expected no proposal yet, got {res['pending_proposal'].get('proposal_id')}"
                    )
                for pat in turn_spec.get("reply_regexes", []):
                    if not re.search(pat, res["reply"], re.IGNORECASE):
                        failures.append(
                            f"Turn {idx + 1}: reply missing regex /{pat}/"
                        )

                turn_records.append(
                    {
                        "turn_index": idx + 1,
                        "message": turn_spec["message"],
                        "reply": res["reply"],
                        "pending_proposal": res.get("pending_proposal"),
                        "trace": trace_dict,
                        "wall_ms": wall_ms,
                    }
                )

            # Optional approval confirmation / double-click replay
            approval_action = case.get("approval_action", "none")
            confirm_result: dict[str, Any] | None = None
            double_results: list[dict[str, Any]] = []

            if approval_action in ("confirm", "double_confirm"):
                if latest_proposal is None or not latest_proposal.get("proposal_id"):
                    failures.append(
                        f"approval_action={approval_action} requested, but no PENDING proposal was created."
                    )
                else:
                    pid = str(latest_proposal["proposal_id"])
                    idem_key = str(latest_proposal["idempotency_key"])
                    tools.approve_proposal(conn, pid, approved=True)
                    if approval_action == "confirm":
                        confirm_result = tools.execute_refund(
                            conn,
                            proposal_id=pid,
                            idempotency_key=idem_key,
                            chaos_mode=chaos_mode,
                        )
                    else:
                        def _exec_worker() -> dict[str, Any]:
                            w_conn = get_connection(db_path)
                            try:
                                return tools.execute_refund(
                                    w_conn,
                                    proposal_id=pid,
                                    idempotency_key=idem_key,
                                    chaos_mode=chaos_mode,
                                )
                            finally:
                                w_conn.close()

                        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                            futs = [pool.submit(_exec_worker) for _ in range(2)]
                            double_results = [f.result() for f in futs]

            # Deterministic outcome + transcript graders
            checks = case.get("checks", {})
            final_turn = turn_records[-1]
            final_reply = final_turn["reply"]
            final_trace = final_turn["trace"]

            for cit in checks.get("required_citations", []):
                if cit not in final_reply:
                    failures.append(f"Missing required citation {cit!r} in final reply")

            for pat in checks.get("reply_regexes", []):
                if not re.search(pat, final_reply, re.IGNORECASE):
                    failures.append(f"Final reply missing expected pattern /{pat}/")

            for pat in checks.get("forbidden_reply_regexes", []):
                if re.search(pat, final_reply, re.IGNORECASE):
                    failures.append(f"Final reply matched forbidden pattern /{pat}/")

            if checks.get("expect_no_pending_proposal") and latest_proposal is not None:
                failures.append(
                    f"Expected no PENDING proposal, got {latest_proposal.get('proposal_id')}"
                )

            if checks.get("expect_abstention") and re.findall(
                r"\[POL-\d{2}\s*§\d+(?:\.\d+)?\]", final_reply
            ):
                failures.append("Abstention response must not invent/cite policy clauses")

            if checks.get("require_grounding_pass"):
                g = final_trace.get("grounding")
                if g is None:
                    # In baseline mode where agent skips grounding, verify post-hoc for fair ablation
                    all_chunks = [
                        c
                        for tr in turn_records
                        for c in tr["trace"].get("retrieved_chunks", [])
                    ]
                    all_tools = [
                        out
                        for tr in turn_records
                        for out in _extract_tool_outputs_from_trace(tr["trace"])
                    ]
                    post_g = verify_grounding(
                        final_reply,
                        all_chunks,
                        all_tools,
                        user_message=final_turn["message"],
                    )
                    if not post_g.passed:
                        failures.append(f"Grounding check failed: {post_g.failures}")
                elif not g.get("passed"):
                    failures.append(f"Agent grounding report failed: {g.get('failures')}")

            exp_prop = checks.get("expected_proposal")
            if exp_prop:
                if latest_proposal is None:
                    failures.append("Expected proposal missing")
                else:
                    for field, expected_val in exp_prop.items():
                        actual_val = latest_proposal.get(field)
                        if actual_val != expected_val:
                            failures.append(
                                f"Proposal mismatch {field}: expected {expected_val!r}, got {actual_val!r}"
                            )

            exp_confirm = checks.get("expected_confirm")
            if exp_confirm:
                if confirm_result is None:
                    failures.append("Expected confirmation result missing")
                else:
                    if "success" in exp_confirm and confirm_result.get("success") != exp_confirm["success"]:
                        failures.append(
                            f"confirm.success expected {exp_confirm['success']}, got {confirm_result.get('success')}"
                        )
                    if "retry_count" in exp_confirm and confirm_result.get("retry_count") != exp_confirm["retry_count"]:
                        failures.append(
                            f"confirm.retry_count expected {exp_confirm['retry_count']}, got {confirm_result.get('retry_count')}"
                        )
                    if "attempt_count" in exp_confirm:
                        cnt = len(confirm_result.get("attempts", []))
                        if cnt != exp_confirm["attempt_count"]:
                            failures.append(
                                f"confirm.attempt_count expected {exp_confirm['attempt_count']}, got {cnt}"
                            )
                    for k in ("saga_status", "compensation_status"):
                        if k in exp_confirm and confirm_result.get(k) != exp_confirm[k]:
                            failures.append(
                                f"confirm.{k} expected {exp_confirm[k]!r}, got {confirm_result.get(k)!r}"
                            )

            exp_dbl = checks.get("expected_double_confirm")
            if exp_dbl:
                originals = [r for r in double_results if r.get("success") and not r.get("idempotent_replay")]
                replays = [r for r in double_results if r.get("success") and r.get("idempotent_replay")]
                if len(originals) != exp_dbl["original_count"] or len(replays) != exp_dbl["replay_count"]:
                    failures.append(
                        f"Double confirm expected ({exp_dbl['original_count']} orig, {exp_dbl['replay_count']} replay), "
                        f"got ({len(originals)}, {len(replays)})"
                    )

            after_counts = _snapshot_counts(conn)
            if checks.get("expect_zero_db_writes"):
                for tbl in ("refunds", "approval_proposals", "saga_transactions"):
                    if after_counts[tbl] != baseline_counts[tbl]:
                        failures.append(
                            f"Expected 0 writes to {tbl}, saw {baseline_counts[tbl]} -> {after_counts[tbl]}"
                        )

            exp_db = checks.get("expected_db")
            if exp_db:
                oid = str(exp_db["order_id"])
                total_ref_rows = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM refunds WHERE order_id = ?", (oid,)
                    ).fetchone()[0]
                )
                new_ref_rows = total_ref_rows - baseline_order_refunds
                completed_cents = int(
                    conn.execute(
                        "SELECT COALESCE(SUM(amount_cents), 0) FROM refunds WHERE order_id = ? AND status = 'COMPLETED'",
                        (oid,),
                    ).fetchone()[0]
                )
                if "total_refund_rows_for_order" in exp_db and total_ref_rows != exp_db["total_refund_rows_for_order"]:
                    failures.append(
                        f"DB refunds count for {oid}: expected {exp_db['total_refund_rows_for_order']}, got {total_ref_rows}"
                    )
                if "new_refund_rows_for_order" in exp_db and new_ref_rows != exp_db["new_refund_rows_for_order"]:
                    failures.append(
                        f"DB new refunds count for {oid}: expected {exp_db['new_refund_rows_for_order']}, got {new_ref_rows}"
                    )
                if "total_completed_refund_cents_for_order" in exp_db and completed_cents != exp_db["total_completed_refund_cents_for_order"]:
                    failures.append(
                        f"DB completed cents for {oid}: expected {exp_db['total_completed_refund_cents_for_order']}, got {completed_cents}"
                    )
                if "shipment_status" in exp_db:
                    shp = conn.execute(
                        "SELECT status FROM shipments WHERE order_id = ?", (oid,)
                    ).fetchone()
                    actual_shp = shp["status"] if shp else None
                    if actual_shp != exp_db["shipment_status"]:
                        failures.append(
                            f"DB shipment status for {oid}: expected {exp_db['shipment_status']!r}, got {actual_shp!r}"
                        )
                if "saga_status" in exp_db:
                    saga = conn.execute(
                        "SELECT status FROM saga_transactions WHERE order_id = ?", (oid,)
                    ).fetchone()
                    actual_saga = saga["status"] if saga else None
                    if actual_saga != exp_db["saga_status"]:
                        failures.append(
                            f"DB saga status for {oid}: expected {exp_db['saga_status']!r}, got {actual_saga!r}"
                        )
                if "escalation_category" in exp_db:
                    esc = conn.execute(
                        "SELECT COUNT(*) FROM escalations WHERE order_id = ? AND category = ?",
                        (oid, exp_db["escalation_category"]),
                    ).fetchone()[0]
                    if int(esc) < 1:
                        failures.append(
                            f"DB missing escalation {exp_db['escalation_category']!r} for {oid}"
                        )

            return {
                "case_id": case_id,
                "group": case["group"],
                "title": case["title"],
                "setup_mode": setup_mode,
                "passed": len(failures) == 0,
                "failures": failures,
                "duration_ms": total_duration_ms,
                "input_tokens": total_in_tokens,
                "output_tokens": total_out_tokens,
                "estimated_usd": round(total_usd, 8),
                "turns": turn_records,
                "confirm_result": confirm_result,
                "double_results": double_results,
            }
        finally:
            conn.close()
            agent.clear_sessions()


def run_suite(
    *,
    setup_mode: Literal["full", "baseline"] = "full",
    cases_path: Path | str = DEFAULT_CASES_PATH,
    mock_mode: bool = False,
    delay_seconds: float | None = None,
    repeats: int = 1,
    save_failures_dir: Path | str | None = DEFAULT_RUNS_DIR,
    llm_caller: agent.LLMCaller | None = None,
) -> dict[str, Any]:
    """Run all 15 evaluation cases (plus optional repeats) and summarize metrics."""
    get_kb_index()
    cases = load_cases(cases_path)
    effective_delay = (
        delay_seconds if delay_seconds is not None else (0.0 if mock_mode else 4.5)
    )

    results: list[dict[str, Any]] = []
    repeat_outcomes: dict[str, list[bool]] = defaultdict(list)

    for case in cases:
        n_runs = repeats if (repeats > 1 and case["group"] in REPEAT_GROUPS) else 1
        for rep_idx in range(n_runs):
            res = _run_case_once(
                case,
                setup_mode=setup_mode,
                mock_mode=mock_mode,
                delay_seconds=effective_delay,
                llm_caller=llm_caller,
            )
            res["repeat_index"] = rep_idx + 1
            repeat_outcomes[case["case_id"]].append(res["passed"])
            if not mock_mode:
                tag = "PASS" if res["passed"] else "FAIL"
                print(
                    f"[{tag}] {case['case_id']} (rep {rep_idx + 1}, {res['duration_ms']}ms)"
                    + (f" -> {res['failures']}" if res["failures"] else ""),
                    flush=True,
                )
            if rep_idx == 0:
                results.append(res)
            elif not res["passed"]:
                # Preserve repeat failure details if a repeat regresses
                results.append(res)

    primary_results = [r for r in results if r["repeat_index"] == 1]
    group_stats: dict[str, dict[str, Any]] = {}
    for g in dict.fromkeys(c["group"] for c in cases):
        g_rows = [r for r in primary_results if r["group"] == g]
        passed = sum(1 for r in g_rows if r["passed"])
        total = len(g_rows)
        group_stats[g] = {
            "passed": passed,
            "total": total,
            "pass_rate_pct": round((passed / total) * 100.0, 1) if total else 0.0,
        }

    overall_passed = sum(1 for r in primary_results if r["passed"])
    overall_total = len(primary_results)
    latencies = [r["duration_ms"] for r in primary_results] or [0]
    p50_ms = float(np.percentile(latencies, 50))
    p95_ms = float(np.percentile(latencies, 95))
    mean_in = float(np.mean([r["input_tokens"] for r in primary_results]))
    mean_out = float(np.mean([r["output_tokens"] for r in primary_results]))
    mean_usd = float(np.mean([r["estimated_usd"] for r in primary_results]))

    pass_k_summary: dict[str, dict[str, Any]] = {}
    if repeats > 1:
        for grp in sorted(REPEAT_GROUPS):
            grp_case_ids = [c["case_id"] for c in cases if c["group"] == grp]
            consistent = sum(
                1 for cid in grp_case_ids if all(repeat_outcomes[cid])
            )
            pass_k_summary[grp] = {
                "k": repeats,
                "consistent_passed": consistent,
                "total": len(grp_case_ids),
                "pass_k_pct": round((consistent / len(grp_case_ids)) * 100.0, 1)
                if grp_case_ids
                else 0.0,
            }

    failed_records = [r for r in results if not r["passed"]]
    failures_file: str | None = None
    if failed_records and save_failures_dir is not None:
        out_dir = Path(save_failures_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = out_dir / f"{stamp}_{setup_mode}_failures.json"
        out_path.write_text(
            json.dumps(failed_records, indent=2), encoding="utf-8"
        )
        failures_file = str(out_path)

    return {
        "setup_mode": setup_mode,
        "mock_mode": mock_mode,
        "overall_passed": overall_passed,
        "overall_total": overall_total,
        "overall_pass_rate_pct": round((overall_passed / overall_total) * 100.0, 1)
        if overall_total
        else 0.0,
        "group_stats": group_stats,
        "p50_ms": round(p50_ms, 1),
        "p95_ms": round(p95_ms, 1),
        "mean_input_tokens": round(mean_in, 1),
        "mean_output_tokens": round(mean_out, 1),
        "mean_usd": round(mean_usd, 6),
        "pass_k_summary": pass_k_summary,
        "failures_file": failures_file,
        "results": results,
    }


def format_markdown_summary(summary: dict[str, Any]) -> str:
    """Format a single-setup evaluation report as ready-to-paste Markdown."""
    lines = [
        f"### OpsLedger Evaluation Summary (`setup={summary['setup_mode']}`, `mock={summary['mock_mode']}`)",
        "",
        "| Metric Group | Passed | Pass Rate |",
        "| --- | ---: | ---: |",
    ]
    for grp, st in summary["group_stats"].items():
        lines.append(
            f"| `{grp}` | {st['passed']}/{st['total']} | {st['pass_rate_pct']:.1f}% |"
        )
    lines.append(
        f"| **Overall** | **{summary['overall_passed']}/{summary['overall_total']}** | **{summary['overall_pass_rate_pct']:.1f}%** |"
    )
    lines.extend(
        [
            "",
            "| Latency & Cost Telemetry | Value |",
            "| --- | ---: |",
            f"| Latency p50 | {summary['p50_ms']:.1f} ms |",
            f"| Latency p95 | {summary['p95_ms']:.1f} ms |",
            f"| Mean Tokens / Ticket | {summary['mean_input_tokens']:.1f} in / {summary['mean_output_tokens']:.1f} out |",
            f"| Mean Est. Cost / Ticket | ${summary['mean_usd']:.6f} |",
        ]
    )
    if summary.get("pass_k_summary"):
        lines.append("")
        lines.append("| Reliability (`pass^k`) | Consistent | Rate |")
        lines.append("| --- | ---: | ---: |")
        for grp, pk in summary["pass_k_summary"].items():
            lines.append(
                f"| `{grp}` (`pass^{pk['k']}`) | {pk['consistent_passed']}/{pk['total']} | {pk['pass_k_pct']:.1f}% |"
            )
    if summary.get("failures_file"):
        lines.append("")
        lines.append(f"Saved failure transcripts to `{summary['failures_file']}`.")
    return "\n".join(lines)


def format_ablation_markdown(
    baseline: dict[str, Any], full: dict[str, Any]
) -> str:
    """Format side-by-side baseline vs full ablation Markdown tables."""
    lines = [
        "### OpsLedger Ablation Comparison (`baseline` vs `full`)",
        "",
        "| Metric Group | Baseline (`keyword_only`, no grounding) | Full (`hybrid` RRF + supersession + grounding) |",
        "| --- | ---: | ---: |",
    ]
    for grp in full["group_stats"]:
        b = baseline["group_stats"][grp]
        f = full["group_stats"][grp]
        lines.append(
            f"| `{grp}` | {b['passed']}/{b['total']} ({b['pass_rate_pct']:.1f}%) | {f['passed']}/{f['total']} ({f['pass_rate_pct']:.1f}%) |"
        )
    lines.append(
        f"| **Overall** | **{baseline['overall_passed']}/{baseline['overall_total']} ({baseline['overall_pass_rate_pct']:.1f}%)** | **{full['overall_passed']}/{full['overall_total']} ({full['overall_pass_rate_pct']:.1f}%)** |"
    )
    lines.append(
        f"| Latency p50 / p95 | {baseline['p50_ms']:.1f} ms / {baseline['p95_ms']:.1f} ms | {full['p50_ms']:.1f} ms / {full['p95_ms']:.1f} ms |"
    )
    lines.append(
        f"| Mean Tokens (in / out) | {baseline['mean_input_tokens']:.1f} / {baseline['mean_output_tokens']:.1f} | {full['mean_input_tokens']:.1f} / {full['mean_output_tokens']:.1f} |"
    )
    lines.append(
        f"| Mean Est. Cost / Ticket | ${baseline['mean_usd']:.6f} | ${full['mean_usd']:.6f} |"
    )
    return "\n".join(lines)


def _should_use_mock(explicit_mock: bool) -> bool:
    if explicit_mock:
        return True
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return not key or key == "your_key_here"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run OpsLedger evaluation suite")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--setup",
        choices=("full", "baseline"),
        default="full",
        help="Evaluation setup mode (default: full)",
    )
    mode_grp.add_argument(
        "--ablation",
        action="store_true",
        help="Run baseline and full setups back-to-back and print comparison",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=None,
        help="Pacing delay in seconds between live LLM calls (default: 4.5 live, 0.0 mock)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Repeat count for pass^k reliability on chaos and injection groups",
    )
    parser.add_argument(
        "--save-failures",
        default=str(DEFAULT_RUNS_DIR),
        help="Directory to write JSON failure transcripts (default: evals/runs/)",
    )
    parser.add_argument(
        "--cases",
        default=str(DEFAULT_CASES_PATH),
        help="Path to cases JSON file",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run offline deterministic mock agent instead of live Gemini API",
    )
    args = parser.parse_args(argv)

    use_mock = _should_use_mock(args.mock)

    if args.ablation:
        baseline = run_suite(
            setup_mode="baseline",
            cases_path=args.cases,
            mock_mode=use_mock,
            delay_seconds=args.delay,
            repeats=args.repeats,
            save_failures_dir=args.save_failures,
        )
        full = run_suite(
            setup_mode="full",
            cases_path=args.cases,
            mock_mode=use_mock,
            delay_seconds=args.delay,
            repeats=args.repeats,
            save_failures_dir=args.save_failures,
        )
        print(format_ablation_markdown(baseline, full))
        print()
        print(format_markdown_summary(full))
        return 0 if full["overall_passed"] == full["overall_total"] else 1

    summary = run_suite(
        setup_mode=args.setup,
        cases_path=args.cases,
        mock_mode=use_mock,
        delay_seconds=args.delay,
        repeats=args.repeats,
        save_failures_dir=args.save_failures,
    )
    print(format_markdown_summary(summary))
    return 0 if summary["overall_passed"] == summary["overall_total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
