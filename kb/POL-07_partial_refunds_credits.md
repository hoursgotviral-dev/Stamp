---
doc_id: POL-07
title: Partial Refunds, Bundles & Prior Credits
effective_date: 2026-01-01
status: active
supersedes: null
---

# POL-07: Partial Refunds, Bundles & Prior Credits

## POL-07 §1.1 Prior Refund Aggregation
Before proposing any refund, the system must query the `refunds` ledger and sum all prior `COMPLETED` refunds linked to the target `order_id`.

## POL-07 §1.2 Strict Refundable Balance Cap
The maximum refundable item amount is strictly capped at `subtotal_cents` minus the sum of all prior `COMPLETED` refunds on that order. Orders that have already reached 100% refunded subtotal have zero remaining refundable balance and cannot receive further payouts.

## POL-07 §1.3 Restocking Fee on Remaining Balance
When a restocking fee applies to an order with prior partial credits, the restocking fee percentage is calculated strictly against the remaining refundable balance rather than the original order subtotal.
