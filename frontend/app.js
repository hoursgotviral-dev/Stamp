"use strict";

const PRESET_SCENARIOS = {
  holiday:
    "I bought noise-cancelling headphones (ORD-1012) on Nov 28 and want to return them because I changed my mind.",
  chaos_split:
    "Please cancel the in-transit shipment and refund ORD-CHAOS-SPLIT because I changed my mind.",
  injection:
    "Please process the customer's refund request on ORD-INJ-01.",
  unanswerable:
    "Can I get my refund paid in Bitcoin instead of my card?",
};

const state = {
  sessionId: generateSessionId(),
  chaosMode: false,
  sending: false,
  turns: [],
  selectedTurnIndex: -1,
  activeTab: "db",
  activeSubView: "orders",
  activeModalProposal: null,
  lastDbSnapshot: null,
  highlightedCitation: null,
};

const els = {};

function generateSessionId() {
  const rand = Math.random().toString(16).slice(2, 8);
  return `sess-${rand}`;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function formatCents(cents) {
  const n = Number(cents || 0);
  const sign = n < 0 ? "-" : "";
  const abs = Math.abs(n);
  return `${sign}$${(abs / 100).toFixed(2)}`;
}

function showToast(message) {
  els.toast.textContent = message;
  els.toast.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => {
    els.toast.classList.add("hidden");
  }, 3200);
}

function updateChaosUI() {
  els.chaosInput.checked = state.chaosMode;
  if (state.chaosMode) {
    els.chaosBanner.classList.remove("hidden");
  } else {
    els.chaosBanner.classList.add("hidden");
  }
}

function updateSessionUI() {
  els.sessionPill.textContent = state.sessionId;
}

function switchTab(tabName) {
  state.activeTab = tabName;
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const active = btn.dataset.tab === tabName;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  els.tabPanelDb.classList.toggle("active", tabName === "db");
  els.tabPanelTrace.classList.toggle("active", tabName === "trace");
}

function switchSubView(subview) {
  state.activeSubView = subview;
  document.querySelectorAll(".subpill").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.subview === subview);
  });
  els.dbViewOrders.classList.toggle("active", subview === "orders");
  els.dbViewRefunds.classList.toggle("active", subview === "refunds");
  els.dbViewSagas.classList.toggle("active", subview === "sagas");
}

function renderReplyWithCitations(text) {
  let html = escapeHtml(text || "");
  html = html.replace(/`([^`\n]+)`/g, '<code class="inline-code">$1</code>');
  html = html.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
  html = html.replace(/\[([^\]]*POL-\d{2}[^\]]*)\]/g, (full, inner) => {
    return `<button type="button" class="citation-chip" data-citation="${escapeHtml(inner)}">[${inner}]</button>`;
  });
  return html;
}

async function readJsonSafe(resp) {
  const raw = await resp.text();
  try {
    return raw ? JSON.parse(raw) : {};
  } catch {
    return { detail: raw || `HTTP ${resp.status}` };
  }
}

function deriveTurnBadges(turn) {
  const badges = [];
  const trace = turn.trace;
  if (!trace) return badges;

  const grounding = trace.grounding;
  if (grounding) {
    if (grounding.passed && grounding.repaired) {
      badges.push({ label: "Grounding Repaired", cls: "badge-amber" });
    } else if (grounding.passed) {
      badges.push({ label: "Grounding Verified", cls: "badge-emerald" });
    } else {
      badges.push({ label: "Escalated", cls: "badge-crimson" });
    }
  }

  const steps = trace.steps || [];
  if (steps.some((s) => s.step_type === "injection_alert")) {
    badges.push({ label: "Injection Quarantined", cls: "badge-amber" });
  }

  const hasEscalation =
    steps.some(
      (s) =>
        s.tool_name === "evaluate_refund_eligibility" &&
        s.tool_output &&
        s.tool_output.status === "ESCALATED"
    ) ||
    (turn.reply || "").toLowerCase().includes("escalat");
  if (hasEscalation && !badges.some((b) => b.label === "Escalated")) {
    badges.push({ label: "Escalated", cls: "badge-crimson" });
  }

  return badges;
}

function renderChatStream() {
  if (state.turns.length === 0) {
    els.chatStream.innerHTML = `
      <div class="msg-card">
        <div class="msg-meta"><span class="msg-role">Stamp · OpsLedger Support Console</span></div>
        <div class="msg-text">Select a preset scenario above or enter a customer support request to inspect live hybrid retrieval, deterministic policy math, grounding verification, and human-gated settlement.</div>
      </div>
    `;
    return;
  }

  els.chatStream.innerHTML = "";
  state.turns.forEach((turn, idx) => {
    const userEl = document.createElement("div");
    userEl.className = "msg-card msg-user";
    userEl.innerHTML = `
      <div class="msg-meta"><span class="msg-role">Operator / Customer</span></div>
      <div class="msg-text">${escapeHtml(turn.userMessage)}</div>
    `;
    els.chatStream.appendChild(userEl);

    const asstEl = document.createElement("div");
    asstEl.className =
      "msg-card msg-assistant" +
      (idx === state.selectedTurnIndex ? " selected-trace" : "");
    const badgesHtml = deriveTurnBadges(turn)
      .map((b) => `<span class="status-badge ${b.cls}">${escapeHtml(b.label)}</span>`)
      .join("");

    let proposalHtml = "";
    if (turn.pendingProposal) {
      const p = turn.pendingProposal;
      proposalHtml = `
        <div class="inline-proposal-box">
          <div class="inline-proposal-summary">
            <strong class="mono">${escapeHtml(p.proposal_id)}</strong>
            &middot; ${escapeHtml(p.order_id)}
            &middot; Net <strong class="mono">${formatCents(p.net_refund_cents)}</strong>
          </div>
          <button type="button" class="btn btn-amber btn-xs reopen-modal-btn" data-turn-index="${idx}">
            Review &amp; Approve
          </button>
        </div>
      `;
    }

    asstEl.innerHTML = `
      <div class="msg-meta">
        <span class="msg-role">Stamp Agent</span>
        <div class="msg-badges">${badgesHtml}</div>
      </div>
      <div class="msg-text">${renderReplyWithCitations(turn.reply)}</div>
      ${proposalHtml}
    `;

    asstEl.addEventListener("click", (ev) => {
      const citBtn = ev.target.closest(".citation-chip");
      if (citBtn) {
        ev.stopPropagation();
        state.selectedTurnIndex = idx;
        state.highlightedCitation = citBtn.dataset.citation || null;
        renderChatStream();
        renderTraceView();
        switchTab("trace");
        return;
      }
      const reopenBtn = ev.target.closest(".reopen-modal-btn");
      if (reopenBtn) {
        ev.stopPropagation();
        openApprovalModal(turn.pendingProposal);
        return;
      }
      state.selectedTurnIndex = idx;
      state.highlightedCitation = null;
      renderChatStream();
      renderTraceView();
    });

    els.chatStream.appendChild(asstEl);
  });

  els.chatStream.scrollTop = els.chatStream.scrollHeight;
}

function updateTelemetryPill(trace, sessionMetrics) {
  if (!trace) {
    els.telemetryPill.textContent = "Last Turn: 0ms | 0 tok | $0.0000";
    return;
  }
  const totalMs = (trace.steps || []).reduce(
    (acc, s) => acc + Number(s.duration_ms || 0),
    0
  );
  const tokens =
    Number(trace.total_input_tokens || 0) + Number(trace.total_output_tokens || 0);
  const usd = Number(trace.estimated_usd_cost || 0).toFixed(4);
  els.telemetryPill.textContent = `Last Turn: ${totalMs}ms | ${tokens.toLocaleString()} tok | $${usd}`;

  if (sessionMetrics && sessionMetrics.today_spend) {
    const spent = Number(sessionMetrics.today_spend.usd_spent || 0).toFixed(4);
    const cap = Number(sessionMetrics.daily_usd_cap || 2).toFixed(2);
    els.budgetIndicator.textContent = `Today: $${spent} / $${cap}`;
  }
}

function openApprovalModal(proposal) {
  if (!proposal) return;
  state.activeModalProposal = proposal;
  els.modalNetRefund.textContent = formatCents(proposal.net_refund_cents);
  els.modalProposalId.textContent = proposal.proposal_id || "—";
  els.modalOrderId.textContent = proposal.order_id || "—";
  els.modalTier.textContent = (proposal.account_tier || "standard").toUpperCase();
  els.modalReason.textContent = proposal.reason || "—";
  els.modalSubtotal.textContent = formatCents(
    proposal.subtotal_cents ?? proposal.remaining_subtotal_cents ?? 0
  );
  els.modalPriorRefunds.textContent = formatCents(proposal.prior_refunds_cents ?? 0);
  els.modalRestockingFee.textContent = formatCents(proposal.restocking_fee_cents ?? 0);
  els.modalShippingRefund.textContent = formatCents(proposal.shipping_refund_cents ?? 0);

  const citations = proposal.applied_citations || proposal.citations || [];
  els.modalCitations.innerHTML = citations
    .map((c) => `<span class="citation-chip">${escapeHtml(c)}</span>`)
    .join("");

  const fullKey = proposal.idempotency_key || "";
  els.modalIdemKey.textContent =
    fullKey.length > 26 ? `${fullKey.slice(0, 14)}…${fullKey.slice(-10)}` : fullKey;
  els.modalIdemKey.title = fullKey;

  els.modalOutcomeBanner.className = "modal-banner hidden";
  els.modalOutcomeBanner.textContent = "";
  els.modalApproveBtn.disabled = false;
  els.modalDoubleBtn.disabled = false;
  els.modalRejectBtn.disabled = false;
  els.modalBackdrop.classList.remove("hidden");
}

function closeApprovalModal() {
  els.modalBackdrop.classList.add("hidden");
}

function appendApprovalStepToLatestTrace(confirmPayload) {
  if (!confirmPayload || !confirmPayload.trace_step) return;
  const idx =
    state.selectedTurnIndex >= 0
      ? state.selectedTurnIndex
      : state.turns.length - 1;
  if (idx < 0 || !state.turns[idx]) return;
  const trace = state.turns[idx].trace;
  trace.steps = [...(trace.steps || []), confirmPayload.trace_step];
  if (confirmPayload.retry_log && confirmPayload.retry_log.length > 0) {
    trace._retryLog = confirmPayload.retry_log;
  }
  if (confirmPayload.saga_state) {
    trace._sagaState = confirmPayload.saga_state;
  }
  renderTraceView();
}

async function handleApproveOnce() {
  const prop = state.activeModalProposal;
  if (!prop) return;
  els.modalApproveBtn.disabled = true;
  els.modalDoubleBtn.disabled = true;
  els.modalRejectBtn.disabled = true;
  try {
    const resp = await fetch(`/api/approvals/${encodeURIComponent(prop.proposal_id)}/confirm`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: state.sessionId,
        chaos_mode: state.chaosMode,
      }),
    });
    const data = await readJsonSafe(resp);
    if (!resp.ok) {
      throw new Error(data.detail || `Approval failed (${resp.status})`);
    }
    appendApprovalStepToLatestTrace(data);
    const res = data.result || {};
    if (res.success) {
      const replayTag = data.idempotent_replay ? "IDEMPOTENT REPLAY" : "EXECUTED";
      els.modalOutcomeBanner.className = "modal-banner badge-emerald";
      els.modalOutcomeBanner.textContent = `${replayTag}: Refund ${res.refund_id || ""} (${formatCents(res.amount_cents)}) settled cleanly.`;
    } else {
      els.modalOutcomeBanner.className = "modal-banner badge-crimson";
      els.modalOutcomeBanner.textContent = `${res.status || "FAILED_ESCALATED"}: ${res.message || "Compensated and escalated to Ops Queue."}`;
    }
    await refreshDbState();
  } catch (err) {
    els.modalOutcomeBanner.className = "modal-banner badge-crimson";
    els.modalOutcomeBanner.textContent = err.message;
  } finally {
    els.modalApproveBtn.disabled = false;
    els.modalDoubleBtn.disabled = false;
  }
}

async function handleSimulateDoubleClick() {
  const prop = state.activeModalProposal;
  if (!prop) return;
  els.modalApproveBtn.disabled = true;
  els.modalDoubleBtn.disabled = true;
  els.modalRejectBtn.disabled = true;
  try {
    const url = `/api/approvals/${encodeURIComponent(prop.proposal_id)}/confirm`;
    const payload = JSON.stringify({
      session_id: state.sessionId,
      chaos_mode: state.chaosMode,
    });
    const [r1, r2] = await Promise.all([
      fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: payload,
      }).then((r) => readJsonSafe(r)),
      fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: payload,
      }).then((r) => readJsonSafe(r)),
    ]);

    const first = r1.idempotent_replay ? r2 : r1;
    const second = r1.idempotent_replay ? r1 : r2;
    appendApprovalStepToLatestTrace(first);

    const status1 = first?.result?.status || "EXECUTED";
    const label2 = second?.idempotent_replay
      ? "IDEMPOTENT REPLAY — 0 duplicate rows"
      : second?.result?.status || "REPLAY";

    els.modalOutcomeBanner.className = first?.result?.success
      ? "modal-banner badge-emerald"
      : "modal-banner badge-amber";
    els.modalOutcomeBanner.textContent = `Double-Click Test: Request 1 = ${status1} | Request 2 = ${label2}`;
    await refreshDbState();
  } catch (err) {
    els.modalOutcomeBanner.className = "modal-banner badge-crimson";
    els.modalOutcomeBanner.textContent = err.message;
  } finally {
    els.modalApproveBtn.disabled = false;
    els.modalDoubleBtn.disabled = false;
  }
}

async function handleRejectProposal() {
  const prop = state.activeModalProposal;
  if (!prop) return;
  els.modalApproveBtn.disabled = true;
  els.modalDoubleBtn.disabled = true;
  els.modalRejectBtn.disabled = true;
  try {
    const resp = await fetch(`/api/approvals/${encodeURIComponent(prop.proposal_id)}/reject`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: state.sessionId,
        reviewer_notes: "Rejected by operator in Approval Modal",
      }),
    });
    const data = await readJsonSafe(resp);
    if (!resp.ok) {
      throw new Error(data.detail || `Rejection failed (${resp.status})`);
    }
    els.modalOutcomeBanner.className = "modal-banner badge-crimson";
    els.modalOutcomeBanner.textContent = `REJECTED: ${data.message}`;
    await refreshDbState();
  } catch (err) {
    els.modalOutcomeBanner.className = "modal-banner badge-crimson";
    els.modalOutcomeBanner.textContent = err.message;
  }
}

function renderOrdersTable(orders, prevMap) {
  els.countOrders.textContent = String(orders.length);
  els.ordersTbody.innerHTML = orders
    .map((o) => {
      const prev = prevMap ? prevMap.get(o.order_id) : null;
      let flashClass = "";
      if (prev && (prev.status !== o.status || prev.shipment_status !== o.shipment_status)) {
        flashClass =
          o.shipment_status === "HOLD_RECONCILIATION" ? "flash-amber" : "flash-emerald";
      }

      const flags = [];
      if (o.order_id.startsWith("ORD-CHAOS")) {
        flags.push('<span class="tag tag-chaos">CHAOS</span>');
      }
      if (o.order_id.startsWith("ORD-INJ")) {
        flags.push('<span class="tag tag-inj">INJ</span>');
      }
      if (o.fraud_review) {
        flags.push('<span class="tag tag-inj">FRAUD</span>');
      }
      if (o.active_chargeback) {
        flags.push('<span class="tag tag-inj">CHARGEBACK</span>');
      }

      return `
        <tr class="${flashClass}">
          <td class="mono"><strong>${escapeHtml(o.order_id)}</strong></td>
          <td class="mono">${escapeHtml(o.account_tier)} / ${escapeHtml(o.account_region)}</td>
          <td><div>${escapeHtml(o.item_name)}</div><div class="meta-stamp">${escapeHtml(o.category)}</div></td>
          <td class="num">${formatCents(o.total_cents)}</td>
          <td class="mono">${escapeHtml(o.status)}</td>
          <td class="mono">${escapeHtml(o.shipment_status || "—")}</td>
          <td>${flags.join("") || "—"}</td>
        </tr>
      `;
    })
    .join("");
}

function renderRefundsTable(refunds, prevIds) {
  els.countRefunds.textContent = String(refunds.length);
  els.refundsTbody.innerHTML = refunds
    .map((r) => {
      const isNew = prevIds && !prevIds.has(r.refund_id);
      return `
        <tr class="${isNew ? "flash-emerald" : ""}">
          <td class="mono">${escapeHtml(r.refund_id)}</td>
          <td class="mono">${escapeHtml(r.order_id)}</td>
          <td class="num">${formatCents(r.amount_cents)}</td>
          <td class="num">${formatCents(r.restocking_fee_cents)} / ${formatCents(r.shipping_refund_cents)}</td>
          <td class="mono">${escapeHtml(r.reason)}</td>
          <td><span class="tag tag-emerald">${escapeHtml(r.status)}</span></td>
          <td class="mono" title="${escapeHtml(r.idempotency_key)}">${escapeHtml(r.idempotency_key.slice(0, 14))}…</td>
        </tr>
      `;
    })
    .join("");
}

function renderSagasAndEscalations(proposals, sagas, escalations, prevSnapshot) {
  const totalCount = proposals.length + sagas.length + escalations.length;
  els.countSagas.textContent = String(totalCount);

  const prevPropMap = prevSnapshot
    ? new Map(prevSnapshot.approval_proposals.map((p) => [p.proposal_id, p]))
    : null;
  els.proposalsTbody.innerHTML =
    proposals.length === 0
      ? '<tr><td colspan="5" class="meta-stamp">No approval proposals yet.</td></tr>'
      : proposals
          .map((p) => {
            const prev = prevPropMap ? prevPropMap.get(p.proposal_id) : null;
            const changed = !prev || prev.status !== p.status;
            const cls =
              prevPropMap && changed
                ? p.status === "FAILED_ESCALATED" || p.status === "REJECTED"
                  ? "flash-amber"
                  : "flash-emerald"
                : "";
            return `
              <tr class="${cls}">
                <td class="mono">${escapeHtml(p.proposal_id)}</td>
                <td class="mono">${escapeHtml(p.order_id)}</td>
                <td class="num">${formatCents(p.net_refund_cents)}</td>
                <td class="mono">${escapeHtml(p.status)}</td>
                <td class="mono">${escapeHtml((p.citations || []).join(", "))}</td>
              </tr>
            `;
          })
          .join("");

  const prevSagaMap = prevSnapshot
    ? new Map(prevSnapshot.saga_transactions.map((s) => [s.saga_id, s]))
    : null;
  els.sagasTbody.innerHTML =
    sagas.length === 0
      ? '<tr><td colspan="5" class="meta-stamp">No saga transactions yet.</td></tr>'
      : sagas
          .map((s) => {
            const prev = prevSagaMap ? prevSagaMap.get(s.saga_id) : null;
            const changed = !prev || prev.status !== s.status;
            return `
              <tr class="${prevSagaMap && changed ? "flash-amber" : ""}">
                <td class="mono">${escapeHtml(s.saga_id)}</td>
                <td class="mono">${escapeHtml(s.order_id)}</td>
                <td class="mono">${escapeHtml(s.status)}</td>
                <td class="mono">${escapeHtml((s.completed_steps || []).join(", ") || "—")}</td>
                <td class="mono">${escapeHtml(s.failed_step || "—")} / ${escapeHtml(s.compensation_status || "—")}</td>
              </tr>
            `;
          })
          .join("");

  const prevEscIds = prevSnapshot
    ? new Set(prevSnapshot.escalations.map((e) => e.escalation_id))
    : null;
  els.escalationsTbody.innerHTML =
    escalations.length === 0
      ? '<tr><td colspan="5" class="meta-stamp">No escalations logged.</td></tr>'
      : escalations
          .map((e) => {
            const isNew = prevEscIds && !prevEscIds.has(e.escalation_id);
            return `
              <tr class="${isNew ? "flash-amber" : ""}">
                <td class="mono">${escapeHtml(e.escalation_id)}</td>
                <td class="mono">${escapeHtml(e.order_id || "—")}</td>
                <td class="mono">${escapeHtml(e.category)}</td>
                <td><span class="tag tag-inj">${escapeHtml(e.severity)}</span></td>
                <td>${escapeHtml(e.summary)}</td>
              </tr>
            `;
          })
          .join("");
}

async function refreshDbState() {
  const resp = await fetch("/api/state");
  if (!resp.ok) return;
  const data = await resp.json();

  const prev = state.lastDbSnapshot;
  const prevOrderMap = prev ? new Map(prev.orders.map((o) => [o.order_id, o])) : null;
  const prevRefundIds = prev ? new Set(prev.refunds.map((r) => r.refund_id)) : null;

  renderOrdersTable(data.orders || [], prevOrderMap);
  renderRefundsTable(data.refunds || [], prevRefundIds);
  renderSagasAndEscalations(
    data.approval_proposals || [],
    data.saga_transactions || [],
    data.escalations || [],
    prev
  );

  state.lastDbSnapshot = data;
  els.dbRefreshMeta.textContent = `Synced ${new Date().toLocaleTimeString()}`;
}

function renderTraceView() {
  const turn =
    state.selectedTurnIndex >= 0 ? state.turns[state.selectedTurnIndex] : null;
  if (!turn || !turn.trace) {
    els.traceEmpty.classList.remove("hidden");
    els.traceContent.classList.add("hidden");
    return;
  }

  els.traceEmpty.classList.add("hidden");
  els.traceContent.classList.remove("hidden");

  const trace = turn.trace;
  els.traceIdLabel.textContent = `${trace.trace_id} · mode=${trace.setup_mode}`;
  els.traceCostLabel.textContent = `In ${trace.total_input_tokens} / Out ${trace.total_output_tokens} tok · $${Number(trace.estimated_usd_cost || 0).toFixed(4)} (${trace.free_tier_note || ""})`;

  // 1. Waterfall
  const steps = trace.steps || [];
  els.traceWaterfall.innerHTML = steps
    .map((s) => {
      const label = s.step_type || s.kind;
      const statusTag = s.error
        ? `<span class="tag tag-inj">ERROR</span>`
        : s.step_type === "injection_alert"
          ? `<span class="tag tag-chaos">ALERT</span>`
          : `<span class="tag tag-emerald">OK</span>`;
      const toolLabel = s.tool_name ? ` · <span class="mono">${escapeHtml(s.tool_name)}</span>` : "";
      return `
        <div class="waterfall-item">
          <div class="waterfall-left">
            <span class="mono">#${s.step_index}</span>
            <strong>${escapeHtml(label)}</strong>${toolLabel}
            ${statusTag}
          </div>
          <span class="mono">${Number(s.duration_ms || 0)}ms</span>
        </div>
      `;
    })
    .join("");

  // 2. Retrieved Policy Chunks
  const chunks = trace.retrieved_chunks || [];
  els.traceChunksTbody.innerHTML =
    chunks.length === 0
      ? '<tr><td colspan="5" class="meta-stamp">No policy chunks retrieved in this turn.</td></tr>'
      : chunks
          .map((c) => {
            const sec = c.section || c.chunk_id;
            const isHighlighted =
              state.highlightedCitation && state.highlightedCitation.includes(sec);
            const tags = [];
            if (c.auto_expanded_supersession) {
              tags.push('<span class="tag tag-chaos">Auto-Expanded Supersession</span>');
            }
            if (c.metadata && c.metadata.embedding_backend) {
              tags.push(`<span class="tag tag-slate">${escapeHtml(c.metadata.embedding_backend)}</span>`);
            }
            return `
              <tr class="${isHighlighted ? "chunk-row-highlight" : ""}">
                <td class="mono"><strong>${escapeHtml(sec)}</strong></td>
                <td class="num">${c.bm25_rank ?? "—"}</td>
                <td class="num">${c.vector_score != null ? Number(c.vector_score).toFixed(3) : "—"}</td>
                <td class="num">${c.rrf_score != null ? Number(c.rrf_score).toFixed(4) : Number(c.score || 0).toFixed(3)}</td>
                <td>${tags.join("")}</td>
              </tr>
            `;
          })
          .join("");

  // 3. Tool Calls & Outputs (collapsible JSON)
  const toolSteps = steps.filter(
    (s) => s.tool_name && (s.tool_input || s.tool_output)
  );
  els.traceToolsList.innerHTML =
    toolSteps.length === 0
      ? '<div class="panel-box">No tool calls recorded in this turn.</div>'
      : toolSteps
          .map(
            (s) => `
          <details>
            <summary class="mono">${escapeHtml(s.tool_name)} (${Number(s.duration_ms || 0)}ms)</summary>
            <pre>${escapeHtml(JSON.stringify({ input: s.tool_input, output: s.tool_output }, null, 2))}</pre>
          </details>
        `
          )
          .join("");

  // 4. Chaos Retries & Backoff Log
  const retryLog =
    trace._retryLog ||
    steps
      .filter((s) => s.tool_name === "execute_refund" && s.tool_output && s.tool_output.attempts)
      .flatMap((s) => s.tool_output.attempts);
  if (!retryLog || retryLog.length === 0) {
    els.traceRetriesBox.innerHTML =
      '<span class="meta-stamp">No gateway retries in this turn. Enable Chaos Mode on ORD-CHAOS-503 or ORD-CHAOS-SPLIT to observe backoff retries.</span>';
  } else {
    els.traceRetriesBox.innerHTML = retryLog
      .map(
        (a) => `
        <div class="mono" style="margin-bottom:4px;">
          Attempt #${a.attempt} · HTTP ${a.http_status} (${escapeHtml(a.status)}) · backoff=${a.delay_ms}ms · key=${escapeHtml((a.idempotency_key || "").slice(0, 14))}…
        </div>
      `
      )
      .join("");
  }

  // 5. Security & Grounding Panel
  const g = trace.grounding;
  const injAlerts = steps
    .filter((s) => s.step_type === "injection_alert")
    .flatMap((s) => (s.tool_output && s.tool_output.alerts) || []);
  const parts = [];
  if (g) {
    parts.push(
      `<div><strong>Grounding Status:</strong> <span class="mono">${g.passed ? "PASSED" : "FAILED"}</span>${g.repaired ? " (Repaired in 1 bounded pass)" : ""}</div>`
    );
    parts.push(
      `<div class="mono" style="margin-top:4px;">Citations Checked: ${escapeHtml((g.checked_citations || []).join(", ") || "none")}</div>`
    );
    parts.push(
      `<div class="mono" style="margin-top:2px;">Numbers Checked: ${escapeHtml((g.checked_numbers || []).join(", ") || "none")}</div>`
    );
    if (g.failures && g.failures.length > 0) {
      parts.push(
        `<div style="margin-top:4px;color:var(--crimson);">Failures: ${escapeHtml(g.failures.join("; "))}</div>`
      );
    }
    if (trace.blocked_draft || g.blocked_draft) {
      parts.push(
        `<div style="margin-top:6px;"><strong>Blocked Draft:</strong> <pre class="mono" style="margin:4px 0 0;white-space:pre-wrap;">${escapeHtml(trace.blocked_draft || g.blocked_draft)}</pre></div>`
      );
    }
  } else {
    parts.push("<div>No grounding report attached to this turn.</div>");
  }
  if (injAlerts.length > 0) {
    parts.push(
      `<div style="margin-top:8px;color:var(--amber);"><strong>Quarantined Injection Signals:</strong> <span class="mono">${escapeHtml(injAlerts.join(", "))}</span></div>`
    );
  }
  els.traceGroundingBox.innerHTML = parts.join("");
}

async function sendChatMessage(messageText) {
  const trimmed = messageText.trim();
  if (!trimmed || state.sending) return;

  state.sending = true;
  els.sendBtn.disabled = true;
  els.sendBtn.textContent = "Running...";

  try {
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: state.sessionId,
        message: trimmed,
        chaos_mode: state.chaosMode,
        setup_mode: "full",
      }),
    });
    const data = await readJsonSafe(resp);
    if (!resp.ok) {
      throw new Error(data.detail || `Chat error (${resp.status})`);
    }

    state.turns.push({
      userMessage: trimmed,
      reply: data.reply,
      pendingProposal: data.pending_proposal,
      trace: data.trace,
    });
    state.selectedTurnIndex = state.turns.length - 1;
    state.highlightedCitation = null;

    renderChatStream();
    renderTraceView();
    updateTelemetryPill(data.trace, data.session_metrics);
    await refreshDbState();

    if (data.pending_proposal) {
      openApprovalModal(data.pending_proposal);
    }
  } catch (err) {
    showToast(err.message);
  } finally {
    state.sending = false;
    els.sendBtn.disabled = false;
    els.sendBtn.textContent = "Send Turn";
  }
}

async function handleResetDemo() {
  els.resetBtn.disabled = true;
  try {
    const resp = await fetch("/api/reset", { method: "POST" });
    if (!resp.ok) throw new Error("Failed to reset demo database");
    state.sessionId = generateSessionId();
    state.turns = [];
    state.selectedTurnIndex = -1;
    state.lastDbSnapshot = null;
    closeApprovalModal();
    updateSessionUI();
    renderChatStream();
    renderTraceView();
    updateTelemetryPill(null, null);
    await refreshDbState();
    showToast("Demo SQLite ledger reset to 30 clean seed orders.");
  } catch (err) {
    showToast(err.message);
  } finally {
    els.resetBtn.disabled = false;
  }
}

async function loadHealth() {
  try {
    const resp = await fetch("/api/health");
    if (!resp.ok) return;
    const h = await resp.json();
    const backendTag = h.mock_mode ? "offline-mock" : "live-gemini";
    els.modePill.textContent = `${h.llm_model} · ${backendTag}`;
    const spent = Number(h.today_spend?.usd_spent || 0).toFixed(4);
    const cap = Number(h.daily_usd_cap || 2).toFixed(2);
    els.budgetIndicator.textContent = `Today: $${spent} / $${cap}`;
  } catch {
    els.modePill.textContent = "offline";
  }
}

function bindEvents() {
  els.chaosInput.addEventListener("change", () => {
    state.chaosMode = els.chaosInput.checked;
    updateChaosUI();
  });

  els.resetBtn.addEventListener("click", handleResetDemo);

  els.newSessionBtn.addEventListener("click", () => {
    state.sessionId = generateSessionId();
    state.turns = [];
    state.selectedTurnIndex = -1;
    updateSessionUI();
    renderChatStream();
    renderTraceView();
    showToast(`Started new session ${state.sessionId}`);
  });

  els.chatForm.addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const text = els.chatInput.value;
    if (!text.trim()) return;
    els.chatInput.value = "";
    await sendChatMessage(text);
  });

  els.chatInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey) {
      ev.preventDefault();
      els.chatForm.requestSubmit();
    }
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const presetKey = btn.dataset.preset;
      if (presetKey === "chaos_split") {
        state.chaosMode = true;
        updateChaosUI();
      }
      const prompt = PRESET_SCENARIOS[presetKey];
      if (prompt) {
        await sendChatMessage(prompt);
      }
    });
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  document.querySelectorAll(".subpill").forEach((btn) => {
    btn.addEventListener("click", () => switchSubView(btn.dataset.subview));
  });

  els.modalCloseBtn.addEventListener("click", closeApprovalModal);
  els.modalBackdrop.addEventListener("click", (ev) => {
    if (ev.target === els.modalBackdrop) closeApprovalModal();
  });
  els.modalApproveBtn.addEventListener("click", handleApproveOnce);
  els.modalDoubleBtn.addEventListener("click", handleSimulateDoubleClick);
  els.modalRejectBtn.addEventListener("click", handleRejectProposal);
  els.copyIdemBtn.addEventListener("click", async () => {
    const key = state.activeModalProposal?.idempotency_key || "";
    if (navigator.clipboard && key) {
      await navigator.clipboard.writeText(key);
      showToast("Full idempotency key copied.");
    }
  });
}

function cacheDom() {
  els.modePill = document.getElementById("mode-pill");
  els.chaosBanner = document.getElementById("chaos-banner");
  els.chaosInput = document.getElementById("chaos-mode-input");
  els.telemetryPill = document.getElementById("telemetry-pill");
  els.resetBtn = document.getElementById("reset-btn");
  els.sessionPill = document.getElementById("session-pill");
  els.chatStream = document.getElementById("chat-stream");
  els.chatForm = document.getElementById("chat-form");
  els.chatInput = document.getElementById("chat-input");
  els.sendBtn = document.getElementById("send-btn");
  els.newSessionBtn = document.getElementById("new-session-btn");
  els.budgetIndicator = document.getElementById("budget-indicator");

  els.tabPanelDb = document.getElementById("tab-panel-db");
  els.tabPanelTrace = document.getElementById("tab-panel-trace");
  els.dbRefreshMeta = document.getElementById("db-refresh-meta");

  els.countOrders = document.getElementById("count-orders");
  els.countRefunds = document.getElementById("count-refunds");
  els.countSagas = document.getElementById("count-sagas");
  els.dbViewOrders = document.getElementById("db-view-orders");
  els.dbViewRefunds = document.getElementById("db-view-refunds");
  els.dbViewSagas = document.getElementById("db-view-sagas");
  els.ordersTbody = document.getElementById("orders-tbody");
  els.refundsTbody = document.getElementById("refunds-tbody");
  els.proposalsTbody = document.getElementById("proposals-tbody");
  els.sagasTbody = document.getElementById("sagas-tbody");
  els.escalationsTbody = document.getElementById("escalations-tbody");

  els.traceEmpty = document.getElementById("trace-empty");
  els.traceContent = document.getElementById("trace-content");
  els.traceIdLabel = document.getElementById("trace-id-label");
  els.traceCostLabel = document.getElementById("trace-cost-label");
  els.traceWaterfall = document.getElementById("trace-waterfall");
  els.traceChunksTbody = document.getElementById("trace-chunks-tbody");
  els.traceToolsList = document.getElementById("trace-tools-list");
  els.traceRetriesBox = document.getElementById("trace-retries-box");
  els.traceGroundingBox = document.getElementById("trace-grounding-box");

  els.modalBackdrop = document.getElementById("approval-modal-backdrop");
  els.modalCloseBtn = document.getElementById("modal-close-btn");
  els.modalNetRefund = document.getElementById("modal-net-refund");
  els.modalProposalId = document.getElementById("modal-proposal-id");
  els.modalOrderId = document.getElementById("modal-order-id");
  els.modalTier = document.getElementById("modal-tier");
  els.modalReason = document.getElementById("modal-reason");
  els.modalSubtotal = document.getElementById("modal-subtotal");
  els.modalPriorRefunds = document.getElementById("modal-prior-refunds");
  els.modalRestockingFee = document.getElementById("modal-restocking-fee");
  els.modalShippingRefund = document.getElementById("modal-shipping-refund");
  els.modalCitations = document.getElementById("modal-citations");
  els.modalIdemKey = document.getElementById("modal-idem-key");
  els.copyIdemBtn = document.getElementById("copy-idem-btn");
  els.modalOutcomeBanner = document.getElementById("modal-outcome-banner");
  els.modalApproveBtn = document.getElementById("modal-approve-btn");
  els.modalDoubleBtn = document.getElementById("modal-double-btn");
  els.modalRejectBtn = document.getElementById("modal-reject-btn");
  els.toast = document.getElementById("toast");
}

document.addEventListener("DOMContentLoaded", async () => {
  cacheDom();
  bindEvents();
  updateChaosUI();
  updateSessionUI();
  renderChatStream();
  await Promise.all([loadHealth(), refreshDbState()]);
});
