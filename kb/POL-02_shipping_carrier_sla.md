---
doc_id: POL-02
title: Shipping, Carrier & SLA Policy
effective_date: 2026-01-01
status: active
supersedes: null
---

# POL-02: Shipping, Carrier & SLA Policy

## POL-02 §1.1 Standard Transit SLA
Standard domestic and regional shipments operate under a 3–5 business day transit Service Level Agreement (SLA) measured from carrier pickup scan to delivery scan against `promised_delivery_at`.

## POL-02 §2.1 Late Delivery Shipping Refund
If a shipment arrives more than 7 calendar days (`>7 days`) past its `promised_delivery_at` timestamp, the customer qualifies for a 100% outbound shipping refund (`late_delivery`) even when keeping the delivered item.

## POL-02 §3.1 Pre-Handoff Shipment Cancellation
Shipments currently in status `LABEL_CREATED` or `IN_TRANSIT` prior to final carrier delivery handoff may be cancelled upon customer request via `cancel_shipment`. Once a shipment reaches `DELIVERED`, pre-delivery cancellation is no longer possible and standard return rules apply.
