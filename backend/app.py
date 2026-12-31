"""FastAPI server for OpsLedger wiring chat, human approvals, Chaos Mode, and UI."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from backend import agent, tools
from backend.db import get_connection, immediate_tx, seed_database
from backend.kb_index import get_kb_index
from backend.models import NonEmptyStr, StrictModel, TraceStep, TraceStepKindEnum
from backend.network import enable_ipv4_first

try:
    from google.genai.errors import APIError as _GenAIAPIError
except ImportError:  # pragma: no cover
    _GenAIAPIError = RuntimeError  # type: ignore[misc, assignment]

_CHAT_UPSTREAM_ERRORS = (_GenAIAPIError, RuntimeError, ValueError, OSError, sqlite3.Error)

enable_ipv4_first()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"

load_dotenv(PROJECT_ROOT / ".env")

limiter = Limiter(key_func=get_remote_address)


class ChatRequest(StrictModel):
    """Request payload for POST /api/chat."""

    session_id: NonEmptyStr = "default"
    message: NonEmptyStr
    chaos_mode: bool = False
    setup_mode: Literal["full", "baseline"] = "full"


class ApprovalActionRequest(StrictModel):
    """Request payload for approval confirmation or rejection."""

    session_id: NonEmptyStr = "default"
    chaos_mode: bool = False
    reviewer_notes: str = ""


def _utc_date_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _get_db_path(app: FastAPI) -> Path:
    configured = getattr(app.state, "db_path", None)
    if configured is not None:
        return Path(configured)
    return Path(os.getenv("DB_PATH", str(PROJECT_ROOT / "data" / "opsledger.db")))


def _get_daily_usd_cap(app: FastAPI) -> float:
    configured = getattr(app.state, "daily_usd_cap", None)
    if configured is not None:
        return float(configured)
    return float(os.getenv("DAILY_USD_CAP", "2.00"))


def _get_llm_model() -> str:
    return os.getenv("LLM_MODEL", agent.DEFAULT_LLM_MODEL)


def _has_live_gemini_key() -> bool:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return bool(key and key != "your_key_here")


def _read_today_spend(conn: sqlite3.Connection) -> dict[str, Any]:
    utc_day = _utc_date_str()
    row = conn.execute(
        "SELECT utc_date, usd_spent, input_tokens, output_tokens FROM daily_spend WHERE utc_date = ?",
        (utc_day,),
    ).fetchone()
    if row is None:
        return {
            "utc_date": utc_day,
            "usd_spent": 0.0,
            "input_tokens": 0,
            "output_tokens": 0,
        }
    return {
        "utc_date": str(row["utc_date"]),
        "usd_spent": float(row["usd_spent"]),
        "input_tokens": int(row["input_tokens"]),
        "output_tokens": int(row["output_tokens"]),
    }


def _record_spend(
    conn: sqlite3.Connection,
    usd_delta: float,
    input_tokens: int,
    output_tokens: int,
) -> dict[str, Any]:
    utc_day = _utc_date_str()
    with immediate_tx(conn):
        conn.execute(
            """
            INSERT INTO daily_spend (utc_date, usd_spent, input_tokens, output_tokens)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(utc_date) DO UPDATE SET
                usd_spent = usd_spent + excluded.usd_spent,
                input_tokens = input_tokens + excluded.input_tokens,
                output_tokens = output_tokens + excluded.output_tokens
            """,
            (utc_day, float(usd_delta), int(input_tokens), int(output_tokens)),
        )
    return _read_today_spend(conn)


def _enrich_pending_proposal(
    conn: sqlite3.Connection, proposal: dict[str, Any] | None
) -> dict[str, Any] | None:
    """Attach server-computed order/account breakdown fields for the Approval Modal."""
    if proposal is None:
        return None
    order_id = str(proposal["order_id"])
    row = conn.execute(
        """
        SELECT o.subtotal_cents, o.shipping_cents, o.total_cents, o.item_name,
               a.tier AS account_tier, a.region AS account_region,
               COALESCE((
                   SELECT SUM(r.amount_cents) FROM refunds r
                   WHERE r.order_id = o.order_id AND r.status = 'COMPLETED'
               ), 0) AS prior_refunds_cents
        FROM orders o
        JOIN accounts a ON a.account_id = o.account_id
        WHERE o.order_id = ?
        """,
        (order_id,),
    ).fetchone()
    enriched = dict(proposal)
    if row is not None:
        enriched["subtotal_cents"] = int(row["subtotal_cents"])
        enriched["shipping_cents"] = int(row["shipping_cents"])
        enriched["total_cents"] = int(row["total_cents"])
        enriched["item_name"] = str(row["item_name"])
        enriched["account_tier"] = str(row["account_tier"])
        enriched["account_region"] = str(row["account_region"])
        enriched["prior_refunds_cents"] = int(row["prior_refunds_cents"])
    return enriched


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite WAL DB and Hybrid Search KBIndex once on startup."""
    db_path = _get_db_path(app)
    seed_database(db_path, force_reset=False)
    app.state.kb_index = get_kb_index()
    yield


def create_app(
    *,
    db_path: str | Path | None = None,
    daily_usd_cap: float | None = None,
    llm_caller: agent.LLMCaller | None = None,
) -> FastAPI:
    """Create and configure the OpsLedger FastAPI application."""
    app = FastAPI(title="Stamp", version="1.0.0", lifespan=lifespan)
    if db_path is not None:
        app.state.db_path = str(db_path)
    if daily_usd_cap is not None:
        app.state.daily_usd_cap = float(daily_usd_cap)
    app.state.llm_caller = llm_caller
    app.state.limiter = limiter

    @app.exception_handler(RateLimitExceeded)
    async def _rate_limit_handler(
        request: Request, exc: RateLimitExceeded
    ) -> JSONResponse:
        del request
        headers = {"Retry-After": "60"}
        return JSONResponse(
            status_code=429,
            content={
                "error": "RATE_LIMIT_EXCEEDED",
                "detail": f"Rate limit exceeded: {exc.detail}",
            },
            headers=headers,
        )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        """Return service health, model config, DB order count, KB chunks, and daily spend."""
        kb = getattr(app.state, "kb_index", None) or get_kb_index()
        conn = get_connection(_get_db_path(app))
        try:
            order_count = int(
                conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
            )
            spend = _read_today_spend(conn)
        finally:
            conn.close()

        return {
            "status": "ok",
            "llm_model": _get_llm_model(),
            "embedding_backend": kb.embedding_backend,
            "mock_mode": (app.state.llm_caller is None and not _has_live_gemini_key()),
            "db_order_count": order_count,
            "kb_chunk_count": len(kb.chunks),
            "daily_usd_cap": _get_daily_usd_cap(app),
            "today_spend": spend,
        }

    @app.post("/api/chat")
    @limiter.limit("15/minute")
    @limiter.limit("120/hour")
    def chat(request: Request, payload: ChatRequest) -> dict[str, Any]:
        """Run one bounded multi-turn agent turn under IP rate limits and USD budget caps."""
        del request
        conn = get_connection(_get_db_path(app))
        try:
            cap = _get_daily_usd_cap(app)
            spend = _read_today_spend(conn)
            if spend["usd_spent"] >= cap:
                raise HTTPException(
                    status_code=429,
                    detail="Daily demo budget reached",
                    headers={"Retry-After": "3600"},
                )

            injected_caller = getattr(app.state, "llm_caller", None)
            use_mock = injected_caller is None and not _has_live_gemini_key()

            try:
                result = agent.run_turn(
                    conn,
                    session_id=payload.session_id,
                    message=payload.message,
                    chaos_mode=payload.chaos_mode,
                    setup_mode=payload.setup_mode,
                    llm_caller=injected_caller,
                    mock_mode=use_mock,
                    model_name=_get_llm_model(),
                )
            except _CHAT_UPSTREAM_ERRORS as exc:
                err_msg = str(exc)
                status_code = (
                    429
                    if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg
                    else 502
                )
                raise HTTPException(
                    status_code=status_code,
                    detail=f"Upstream LLM error ({_get_llm_model()}): {err_msg}",
                ) from exc

            trace = result["trace"]
            updated_spend = _record_spend(
                conn,
                usd_delta=trace.estimated_usd_cost,
                input_tokens=trace.total_input_tokens,
                output_tokens=trace.total_output_tokens,
            )
            enriched_proposal = _enrich_pending_proposal(
                conn, result.get("pending_proposal")
            )

            session_metrics = dict(result["session_metrics"])
            session_metrics["today_spend"] = updated_spend
            session_metrics["daily_usd_cap"] = cap

            return {
                "reply": result["reply"],
                "pending_proposal": enriched_proposal,
                "trace": trace.model_dump(mode="json"),
                "session_metrics": session_metrics,
            }
        finally:
            conn.close()

    @app.post("/api/approvals/{proposal_id}/confirm")
    def confirm_approval(
        proposal_id: str,
        payload: ApprovalActionRequest | None = None,
    ) -> dict[str, Any]:
        """Confirm human approval and atomically execute the refund proposal."""
        body = payload or ApprovalActionRequest()
        t0 = time.perf_counter()
        conn = get_connection(_get_db_path(app))
        try:
            row = conn.execute(
                "SELECT * FROM approval_proposals WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
            if row is None:
                raise HTTPException(
                    status_code=404, detail=f"Proposal {proposal_id!r} not found"
                )

            if row["status"] == "PENDING":
                tools.approve_proposal(conn, proposal_id, approved=True)
            elif row["status"] == "REJECTED":
                raise HTTPException(
                    status_code=409,
                    detail=f"Proposal {proposal_id!r} was already rejected.",
                )

            try:
                exec_res = tools.execute_refund(
                    conn,
                    proposal_id=proposal_id,
                    idempotency_key=str(row["idempotency_key"]),
                    chaos_mode=body.chaos_mode,
                )
            except tools.IdempotencyConflictError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc

            saga_row = conn.execute(
                """
                SELECT * FROM saga_transactions
                WHERE proposal_id = ? OR idempotency_key = ?
                ORDER BY updated_at DESC LIMIT 1
                """,
                (proposal_id, str(row["idempotency_key"])),
            ).fetchone()
            saga_state = (
                {
                    **dict(saga_row),
                    "completed_steps": json.loads(
                        saga_row["completed_steps_json"] or "[]"
                    ),
                }
                if saga_row is not None
                else None
            )

            esc_row = conn.execute(
                """
                SELECT * FROM escalations
                WHERE order_id = ?
                ORDER BY created_at DESC LIMIT 1
                """,
                (str(row["order_id"]),),
            ).fetchone()
            escalation = (
                {
                    **dict(esc_row),
                    "details": json.loads(esc_row["details_json"] or "{}"),
                }
                if esc_row is not None
                else None
            )

            duration_ms = int((time.perf_counter() - t0) * 1000)
            trace_step = TraceStep(
                step_index=0,
                timestamp=_utc_now_iso(),
                kind=TraceStepKindEnum.APPROVAL_GATE,
                step_type="approval_confirm",
                tool_name="execute_refund",
                tool_input={
                    "proposal_id": proposal_id,
                    "idempotency_key": str(row["idempotency_key"]),
                    "chaos_mode": body.chaos_mode,
                },
                tool_output=exec_res,
                duration_ms=duration_ms,
                retry_count=int(exec_res.get("retry_count", 0)),
                error=exec_res.get("error"),
                notes=exec_res.get("message"),
            ).model_dump(mode="json")

            agent.append_verified_system_event(
                body.session_id,
                (
                    f"Human approved proposal {proposal_id} for {row['order_id']}: "
                    f"status={exec_res.get('status')}, "
                    f"idempotent_replay={exec_res.get('idempotent_replay')}, "
                    f"message={exec_res.get('message')}"
                ),
            )

            return {
                "result": exec_res,
                "idempotent_replay": bool(exec_res.get("idempotent_replay", False)),
                "retry_log": exec_res.get("attempts", []),
                "saga_state": saga_state,
                "escalation": escalation,
                "trace_step": trace_step,
            }
        finally:
            conn.close()

    @app.post("/api/approvals/{proposal_id}/reject")
    def reject_approval(
        proposal_id: str,
        payload: ApprovalActionRequest | None = None,
    ) -> dict[str, Any]:
        """Reject a PENDING refund proposal and log the rejection in session memory."""
        body = payload or ApprovalActionRequest()
        conn = get_connection(_get_db_path(app))
        try:
            row = conn.execute(
                "SELECT * FROM approval_proposals WHERE proposal_id = ?",
                (proposal_id,),
            ).fetchone()
            if row is None:
                raise HTTPException(
                    status_code=404, detail=f"Proposal {proposal_id!r} not found"
                )
            if row["status"] == "EXECUTED":
                raise HTTPException(
                    status_code=409,
                    detail=f"Proposal {proposal_id!r} is already EXECUTED and cannot be rejected.",
                )

            updated = tools.approve_proposal(conn, proposal_id, approved=False)
            note_suffix = (
                f" Notes: {body.reviewer_notes}"
                if body.reviewer_notes.strip()
                else ""
            )
            agent.append_verified_system_event(
                body.session_id,
                f"Human operator REJECTED proposal {proposal_id} for {updated['order_id']}.{note_suffix}",
            )
            return {
                "proposal_id": updated["proposal_id"],
                "order_id": updated["order_id"],
                "status": updated["status"],
                "message": f"Proposal {proposal_id} marked REJECTED.",
            }
        finally:
            conn.close()

    @app.get("/api/state")
    def get_state() -> dict[str, Any]:
        """Return live read-only SQLite snapshots for the UI tables."""
        conn = get_connection(_get_db_path(app))
        try:
            orders = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT o.*, a.name AS account_name, a.tier AS account_tier,
                           a.region AS account_region,
                           s.shipment_id, s.carrier, s.tracking_number,
                           s.status AS shipment_status, s.promised_delivery_at,
                           s.delivery_notes
                    FROM orders o
                    JOIN accounts a ON a.account_id = o.account_id
                    LEFT JOIN shipments s ON s.order_id = o.order_id
                    ORDER BY o.order_id ASC
                    """
                ).fetchall()
            ]
            refunds = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM refunds ORDER BY created_at DESC, refund_id ASC"
                ).fetchall()
            ]
            proposals = [
                {
                    **dict(r),
                    "citations": json.loads(r["citations_json"] or "[]"),
                }
                for r in conn.execute(
                    "SELECT * FROM approval_proposals ORDER BY created_at DESC, proposal_id ASC"
                ).fetchall()
            ]
            sagas = [
                {
                    **dict(r),
                    "completed_steps": json.loads(r["completed_steps_json"] or "[]"),
                }
                for r in conn.execute(
                    "SELECT * FROM saga_transactions ORDER BY updated_at DESC, saga_id ASC"
                ).fetchall()
            ]
            escalations = [
                {
                    **dict(r),
                    "details": json.loads(r["details_json"] or "{}"),
                }
                for r in conn.execute(
                    "SELECT * FROM escalations ORDER BY created_at DESC, escalation_id ASC"
                ).fetchall()
            ]
            spend = _read_today_spend(conn)
            return {
                "orders": orders,
                "refunds": refunds,
                "approval_proposals": proposals,
                "saga_transactions": sagas,
                "escalations": escalations,
                "today_spend": spend,
            }
        finally:
            conn.close()

    @app.post("/api/reset")
    def reset_demo() -> dict[str, Any]:
        """Reset SQLite database to the 30-order seed state and clear sessions."""
        counts = seed_database(_get_db_path(app), force_reset=True)
        agent.clear_sessions()
        try:
            limiter._storage.reset()
        except AttributeError:
            pass
        return {"status": "reset", "counts": counts}

    if FRONTEND_DIR.exists():
        app.mount(
            "/",
            StaticFiles(directory=str(FRONTEND_DIR), html=True),
            name="frontend",
        )

    return app


app = create_app()
