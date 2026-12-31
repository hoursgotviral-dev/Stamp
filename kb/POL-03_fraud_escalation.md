---
doc_id: POL-03
title: Fraud Escalation & High-Risk Holds
effective_date: 2026-01-01
status: active
supersedes: null
---

# POL-03: Fraud Escalation & High-Risk Holds

## POL-03 §1.1 Mandatory Compliance Escalation & Automated Refund Prohibition
Any order flagged with `fraud_review=true` or having an order total greater than $1,500.00 (`total_cents > 150000`) requires immediate manual escalation to the Compliance queue. Automated refund proposals and refund executions are strictly prohibited on flagged or high-value orders.

## POL-03 §1.2 Precedence Over All Tier and Warranty Rules
Hold and escalation requirements under POL-03 §1.1 explicitly override all account tier privileges (POL-06), defective or warranty remedies (POL-04), regional exceptions (POL-05), and seasonal addenda (POL-10). Enterprise auto-refund eligibility never bypasses fraud or high-value Compliance review.
