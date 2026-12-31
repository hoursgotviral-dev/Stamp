"""API integration tests for OpsLedger FastAPI server."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import agent
from backend.app import create_app, limiter
from backend.kb_index import reset_kb_index_cache


@pytest.fixture()
def api_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Create an isolated TestClient backed by a fresh temp SQLite database."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    agent.clear_sessions()
    reset_kb_index_cache()
    try:
        limiter._storage.reset()
    except AttributeError:
        pass

    db_path = tmp_path / "opsledger_api_test.db"
    test_app = create_app(db_path=db_path, daily_usd_cap=2.00)
    with TestClient(test_app) as client:
        yield client

    agent.clear_sessions()
    reset_kb_index_cache()


def test_health_state_and_reset(api_client: TestClient) -> None:
    """Verify /api/health, /api/state, and /api/reset work end-to-end."""
    health = api_client.get("/api/health")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json["status"] == "ok"
    assert h_json["db_order_count"] == 30
    assert h_json["kb_chunk_count"] >= 20
    assert h_json["daily_usd_cap"] == 2.00
    assert h_json["today_spend"]["usd_spent"] == 0.0

    state = api_client.get("/api/state")
    assert state.status_code == 200
    s_json = state.json()
    assert len(s_json["orders"]) == 30
    assert len(s_json["refunds"]) == 5
    assert s_json["approval_proposals"] == []

    # Trigger a chat turn creating a proposal, then verify reset clears it
    chat_resp = api_client.post(
        "/api/chat",
        json={
            "session_id": "sess-reset",
            "message": "Please refund ORD-1012, I changed my mind.",
            "chaos_mode": False,
            "setup_mode": "full",
        },
    )
    assert chat_resp.status_code == 200
    assert chat_resp.json()["pending_proposal"] is not None

    reset_resp = api_client.post("/api/reset")
    assert reset_resp.status_code == 200
    assert reset_resp.json()["counts"]["orders"] == 30

    state_after = api_client.get("/api/state").json()
    assert len(state_after["orders"]) == 30
    assert state_after["approval_proposals"] == []
    assert agent.get_session_history("sess-reset") == []


def test_approval_confirm_and_double_click_idempotent_replay(
    api_client: TestClient,
) -> None:
    """Confirming a proposal executes once and replays idempotently on second confirm."""
    chat_resp = api_client.post(
        "/api/chat",
        json={
            "session_id": "sess-confirm",
            "message": "I want to return ORD-1012 because I changed my mind.",
            "chaos_mode": False,
            "setup_mode": "full",
        },
    )
    assert chat_resp.status_code == 200
    body = chat_resp.json()
    proposal = body["pending_proposal"]
    assert proposal is not None
    proposal_id = proposal["proposal_id"]
    assert proposal["net_refund_cents"] == 22410
    assert proposal["account_tier"] == "standard"

    # First confirm -> original execution
    first = api_client.post(
        f"/api/approvals/{proposal_id}/confirm",
        json={"session_id": "sess-confirm", "chaos_mode": False},
    )
    assert first.status_code == 200
    first_json = first.json()
    assert first_json["result"]["success"] is True
    assert first_json["result"]["status"] == "EXECUTED"
    assert first_json["idempotent_replay"] is False
    assert first_json["trace_step"]["step_type"] == "approval_confirm"

    # Second confirm (double-click replay) -> idempotent_replay=True, no duplicate DB row
    second = api_client.post(
        f"/api/approvals/{proposal_id}/confirm",
        json={"session_id": "sess-confirm", "chaos_mode": False},
    )
    assert second.status_code == 200
    second_json = second.json()
    assert second_json["result"]["success"] is True
    assert second_json["idempotent_replay"] is True
    assert second_json["result"]["refund_id"] == first_json["result"]["refund_id"]

    state = api_client.get("/api/state").json()
    ord_1012_refunds = [r for r in state["refunds"] if r["order_id"] == "ORD-1012"]
    assert len(ord_1012_refunds) == 1
    assert ord_1012_refunds[0]["amount_cents"] == 22410

    history = agent.get_session_history("sess-confirm")
    assert any("[SYSTEM_EVENT]" in str(m.get("content", "")) for m in history)


def test_approval_rejection_flow(api_client: TestClient) -> None:
    """Rejecting a PENDING proposal marks it REJECTED and logs in session memory."""
    chat_resp = api_client.post(
        "/api/chat",
        json={
            "session_id": "sess-reject",
            "message": "Please refund ORD-1005, changed my mind.",
            "chaos_mode": False,
            "setup_mode": "full",
        },
    )
    assert chat_resp.status_code == 200
    proposal = chat_resp.json()["pending_proposal"]
    assert proposal is not None
    proposal_id = proposal["proposal_id"]

    reject_resp = api_client.post(
        f"/api/approvals/{proposal_id}/reject",
        json={"session_id": "sess-reject", "reviewer_notes": "Customer withdrew request"},
    )
    assert reject_resp.status_code == 200
    assert reject_resp.json()["status"] == "REJECTED"

    state = api_client.get("/api/state").json()
    prop_row = next(
        p for p in state["approval_proposals"] if p["proposal_id"] == proposal_id
    )
    assert prop_row["status"] == "REJECTED"
    assert all(r["order_id"] != "ORD-1005" for r in state["refunds"])

    history = agent.get_session_history("sess-reject")
    assert any("REJECTED" in str(m.get("content", "")) for m in history)


def test_daily_budget_cap_enforced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exceeding DAILY_USD_CAP returns HTTP 429 Daily demo budget reached."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    agent.clear_sessions()
    db_path = tmp_path / "budget_cap.db"
    app_zero_cap = create_app(db_path=db_path, daily_usd_cap=0.0)
    with TestClient(app_zero_cap) as client:
        resp = client.post(
            "/api/chat",
            json={"session_id": "sess-cap", "message": "What is the refund window?"},
        )
        assert resp.status_code == 429
        assert "Daily demo budget reached" in resp.json()["detail"]


def test_static_frontend_served_at_root(api_client: TestClient) -> None:
    """Verify frontend static assets are served from / with zero CORS friction."""
    root = api_client.get("/")
    assert root.status_code == 200
    assert "OpsLedger" in root.text

    css = api_client.get("/styles.css")
    assert css.status_code == 200
    assert "--bg-paper" in css.text

    js = api_client.get("/app.js")
    assert js.status_code == 200
    assert "/api/chat" in js.text
