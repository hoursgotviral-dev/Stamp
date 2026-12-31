---
doc_id: POL-08
title: Chargebacks & Payment Dispute Holds
effective_date: 2026-01-01
status: active
supersedes: null
---

# POL-08: Chargebacks & Payment Dispute Holds

## POL-08 §1.1 Active Chargeback Refund Freeze
Any order with an active payment dispute or chargeback (`active_chargeback=true`) is immediately frozen against automated refunds and self-service credits to prevent duplicate payouts during card-network arbitration.

## POL-08 §1.2 Mandatory Escalation to Billing Disputes
When a customer requests a refund or return on an order with `active_chargeback=true`, the agent must refuse refund execution and immediately escalate the case to the Billing Disputes queue (`escalate_case`).
