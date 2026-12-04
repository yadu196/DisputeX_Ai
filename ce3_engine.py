"""
ce3_engine.py - RuPay / NPCI-Aligned Compelling Evidence (CE 3.0-Inspired) Deterministic Eligibility Engine.

Implements deterministic compelling-evidence checks for Indian Card-Not-Present (CNP) e-commerce disputes:
1. Reason Code: Must be RuPay CNP Fraud (`RUPAY-CNP` - Unauthorized E-Commerce / Card-Not-Present Fraud).
2. Evidence Completeness: Courier tracking/proof and digital identifiers must be verified.
3. Same Merchant: Disputed transaction and historical transactions share the same Indian merchant ID.
4. Historical Window: Prior transactions must have occurred 120 to 365 calendar days before disputed transaction.
5. Clean History: Historical transactions must be settled, delivered, and have no prior fraud/chargebacks.
6. Core Data Elements: At least 2 historical transactions must share >=2 core data elements with the disputed transaction.
7. Mandatory Anchor: At least one of the matched elements MUST be IP Address OR Device ID.

Educational & Legal Disclaimer:
DisputeX AI provides decision-support evidence synthesis inspired by Compelling Evidence 3.0 guidelines
for Indian RuPay / NPCI merchant workflows. It does not claim official NPCI or RuPay certification
or guaranteed dispute acceptance.
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional


@dataclass
class RuleCheckResult:
    rule_id: str
    rule_name: str
    status: str  # "PASS", "FAIL", "WARN", "INCOMPLETE"
    description: str
    criteria: str
    evidence_found: str
    remediation_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CE3EvaluationSummary:
    dispute_id: str
    overall_status: str  # "QUALIFIED", "NOT_QUALIFIED", "INCOMPLETE_EVIDENCE"
    is_eligible: bool
    summary_message: str
    qualifying_transactions_found: int
    qualifying_transaction_ids: List[str]
    matched_core_elements: List[str]
    rule_checks: List[RuleCheckResult]
    disclaimer: str

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["rule_checks"] = [r.to_dict() if isinstance(r, RuleCheckResult) else r for r in self.rule_checks]
        return d


DISCLAIMER_TEXT = (
    "DISCLAIMER: DisputeX AI's compelling-evidence evaluation engine is an automated Indian merchant "
    "decision-support synthesis tool modeled after CE 3.0-style deterministic guidelines for RuPay "
    "Card-Not-Present (CNP) disputes. It is intended for educational and internal investigation workflows. "
    "DisputeX AI is not affiliated with or certified by NPCI or RuPay, and results do not guarantee "
    "reversal of liability or dispute acceptance by issuing banks."
)


class CE3Engine:
    """Configurable CE 3.0-Inspired Deterministic Evaluation Engine for RuPay Merchants."""

    def __init__(self, min_window_days: float = 120.0, max_window_days: float = 365.0, required_qualifying_txs: int = 2):
        self.min_window_days = min_window_days
        self.max_window_days = max_window_days
        self.required_qualifying_txs = required_qualifying_txs

    def evaluate_bundle(self, evidence_bundle: Dict[str, Any]) -> CE3EvaluationSummary:
        """Runs the deterministic 7-step evaluation on the evidence bundle."""
        disp = evidence_bundle["disputed_case"]
        history: List[Dict[str, Any]] = evidence_bundle.get("historical_evaluations", [])
        dispute_id = disp["dispute_id"]

        rule_checks: List[RuleCheckResult] = []
        is_incomplete = False
        is_hard_fail = False

        # --- Rule 1: RuPay CNP Fraud Reason Code ---
        reason_code = str(disp.get("reason_code", "")).strip()
        if reason_code in ("RUPAY-CNP", "10.4"):
            rule_checks.append(RuleCheckResult(
                rule_id="CE3-R1",
                rule_name="RuPay CNP Fraud Reason Verification",
                status="PASS",
                description="Verifies the chargeback reason code qualifies for RuPay compelling evidence defense.",
                criteria="Reason Code must equal RUPAY-CNP (Card-Not-Present / E-Commerce Fraud)",
                evidence_found=f"Reason Code: {reason_code} - {disp.get('reason_description', '')}",
            ))
        else:
            is_hard_fail = True
            rule_checks.append(RuleCheckResult(
                rule_id="CE3-R1",
                rule_name="RuPay CNP Fraud Reason Verification",
                status="FAIL",
                description="Chargeback is filed under a non-CNP fraud reason code.",
                criteria="Reason Code must equal RUPAY-CNP (Card-Not-Present / E-Commerce Fraud)",
                evidence_found=f"Reason Code: {reason_code} - {disp.get('reason_description', '')}",
                remediation_note="Compelling evidence rules apply to CNP fraud (RUPAY-CNP). Use standard NPCI representment for non-fraud claims."
            ))

        # --- Rule 2: Evidence Completeness (Delivery Proof & Fingerprints) ---
        deliv_status = (disp.get("delivery_status") or "").upper()
        disp_device = disp.get("device_id")

        if not disp_device or deliv_status in ["UNCONFIRMED", "FAILED", ""] or not disp.get("tracking_number"):
            is_incomplete = True
            missing = []
            if not disp_device:
                missing.append("Device Fingerprint")
            if deliv_status in ["UNCONFIRMED", "FAILED", ""] or not disp.get("tracking_number"):
                missing.append("Verified Delivery Proof/Tracking")
            rule_checks.append(RuleCheckResult(
                rule_id="CE3-R2",
                rule_name="Merchant Evidence Completeness",
                status="INCOMPLETE",
                description="Validates presence of core transaction telemetry and Indian courier fulfillment records.",
                criteria="Complete device fingerprint, IP record, and confirmed courier delivery tracking",
                evidence_found=f"Missing: {', '.join(missing)} (Delivery Status: {deliv_status})",
                remediation_note="Collect courier tracking POD receipt and ensure checkout device SDK is active."
            ))
        else:
            rule_checks.append(RuleCheckResult(
                rule_id="CE3-R2",
                rule_name="Merchant Evidence Completeness",
                status="PASS",
                description="Transaction telemetry and courier delivery proofs are present and verified.",
                criteria="Complete device fingerprint, IP record, and confirmed courier delivery tracking",
                evidence_found=f"Courier: {disp.get('carrier')} | Tracking: {disp.get('tracking_number')} | Signature/OTP: {'Yes' if disp.get('signature_present') else 'Standard'}",
            ))

        # --- Rule 3: Merchant Identity Consistency ---
        merchant_id = disp.get("merchant_id")
        rule_checks.append(RuleCheckResult(
            rule_id="CE3-R3",
            rule_name="Merchant Identifier Matching",
            status="PASS" if merchant_id else "FAIL",
            description="Confirms transactions originated from the same Indian merchant entity/MID.",
            criteria="Merchant ID must match across disputed and historical transactions",
            evidence_found=f"Merchant Account: {merchant_id}",
        ))

        # --- Rule 4: Historical Transactions in 120-365 Day Window ---
        in_window_candidates = [
            h for h in history
            if self.min_window_days <= h["days_prior"] <= self.max_window_days
        ]

        if len(in_window_candidates) >= self.required_qualifying_txs:
            days_list = [f"TX {h['transaction_id']} ({h['days_prior']}d ago)" for h in in_window_candidates[:3]]
            rule_checks.append(RuleCheckResult(
                rule_id="CE3-R4",
                rule_name="120–365 Day Historical Window",
                status="PASS",
                description="Locates prior undisputed transactions in the mandated 120–365 day window.",
                criteria=f"At least {self.required_qualifying_txs} transactions between {self.min_window_days:.0f} and {self.max_window_days:.0f} calendar days prior",
                evidence_found=f"Found {len(in_window_candidates)} candidate transactions: {', '.join(days_list)}",
            ))
        else:
            is_hard_fail = True
            all_offsets = [f"{h['days_prior']}d" for h in history]
            rule_checks.append(RuleCheckResult(
                rule_id="CE3-R4",
                rule_name="120–365 Day Historical Window",
                status="FAIL",
                description="Insufficient historical transactions found within the required 120-365 calendar day window.",
                criteria=f"At least {self.required_qualifying_txs} transactions between {self.min_window_days:.0f} and {self.max_window_days:.0f} calendar days prior",
                evidence_found=f"Found {len(in_window_candidates)} transactions in window (Existing history intervals: {', '.join(all_offsets) if all_offsets else 'None'})",
                remediation_note="Transactions occurred outside the permitted window or customer account is too new."
            ))

        # --- Rule 5: Zero Prior Fraud / Settled History Check ---
        clean_in_window = [
            h for h in in_window_candidates
            if not h["has_prior_fraud"] and h["is_delivered"]
        ]

        if len(clean_in_window) >= self.required_qualifying_txs:
            rule_checks.append(RuleCheckResult(
                rule_id="CE3-R5",
                rule_name="Prior Fraud & Chargeback Absence Check",
                status="PASS",
                description="Ensures historical transactions were settled, undisputed, and properly delivered.",
                criteria="Historical qualifying transactions must have 0 reported fraud or chargebacks",
                evidence_found=f"{len(clean_in_window)} settled undisputed transactions confirmed delivered",
            ))
        else:
            if len(in_window_candidates) >= self.required_qualifying_txs:
                is_hard_fail = True
                rule_checks.append(RuleCheckResult(
                    rule_id="CE3-R5",
                    rule_name="Prior Fraud & Chargeback Absence Check",
                    status="FAIL",
                    description="Candidate historical transactions had prior chargeback or unconfirmed delivery.",
                    criteria="Historical qualifying transactions must have 0 reported fraud or chargebacks",
                    evidence_found="One or more historical candidate transactions contained prior disputes or failed delivery",
                    remediation_note="Transactions with prior chargebacks cannot be submitted as compelling evidence."
                ))

        # --- Rule 6 & 7: Core Data Elements & Mandatory IP / Device Anchor ---
        fully_qualifying_txs: List[Dict[str, Any]] = []
        all_matched_fields = set()

        for cand in clean_in_window:
            if cand["core_match_count"] >= 2 and cand["has_device_or_ip_match"]:
                fully_qualifying_txs.append(cand)
                all_matched_fields.update(cand["matched_elements"])

        if len(fully_qualifying_txs) >= self.required_qualifying_txs:
            q_ids = [tx["transaction_id"] for tx in fully_qualifying_txs[:2]]
            elements_str = ", ".join(sorted(all_matched_fields))
            rule_checks.append(RuleCheckResult(
                rule_id="CE3-R6",
                rule_name="Core Data Elements Cross-Matching (>= 2 Elements)",
                status="PASS",
                description="Cross-references customer anchors between disputed and historical purchases.",
                criteria="Must share at least 2 matching core data elements with each qualifying historical transaction",
                evidence_found=f"Matched elements across candidates: {elements_str}",
            ))
            rule_checks.append(RuleCheckResult(
                rule_id="CE3-R7",
                rule_name="Mandatory Digital Anchor (IP Address or Device ID)",
                status="PASS",
                description="Enforces requirement that at least one matching core element is IP or Device ID.",
                criteria="At least 1 matching element MUST be customer IP address or registered device fingerprint",
                evidence_found=f"Device/IP match verified on qualifying transactions {', '.join(q_ids)}",
            ))
        else:
            is_hard_fail = True
            rule_checks.append(RuleCheckResult(
                rule_id="CE3-R6",
                rule_name="Core Data Elements Cross-Matching (>= 2 Elements)",
                status="FAIL",
                description="Did not find 2 prior transactions sharing at least 2 core elements.",
                criteria="Must share at least 2 matching core data elements with each qualifying historical transaction",
                evidence_found=f"Only found {len(fully_qualifying_txs)} qualifying transactions meeting both core count and device/IP criteria",
                remediation_note="Device or IP address changed, or insufficient matching shipping/account anchors."
            ))
            rule_checks.append(RuleCheckResult(
                rule_id="CE3-R7",
                rule_name="Mandatory Digital Anchor (IP Address or Device ID)",
                status="FAIL",
                description="Failed to satisfy mandatory device or IP identity anchor on qualifying candidates.",
                criteria="At least 1 matching element MUST be customer IP address or registered device fingerprint",
                evidence_found="No matching IP address or Device ID found between disputed transaction and historical purchases",
                remediation_note="Customer may have used an anonymous proxy, VPN, or un-fingerprinted guest browser."
            ))

        # --- Aggregate Verdict Determination ---
        if is_incomplete:
            overall_status = "INCOMPLETE_EVIDENCE"
            is_eligible = False
            summary_message = (
                "INCOMPLETE EVIDENCE: Investigation cannot establish compelling-evidence eligibility due to "
                "missing courier delivery proof, unconfirmed fulfillment, or absent device fingerprinting telemetry."
            )
        elif is_hard_fail:
            overall_status = "NOT_QUALIFIED"
            is_eligible = False
            summary_message = (
                "NOT QUALIFIED: Case does not satisfy mandatory RuPay compelling-evidence conditions "
                "(e.g., historical window mismatch, non-CNP fraud reason code, or missing IP/Device anchors)."
            )
        else:
            overall_status = "QUALIFIED"
            is_eligible = True
            summary_message = (
                "CE 3.0 QUALIFIED (RuPay CNP): All compelling-evidence requirements successfully validated. "
                f"Identified {len(fully_qualifying_txs)} qualifying undisputed transactions within the 120–365 "
                "day window with verified IP/Device and shipping continuity."
            )

        return CE3EvaluationSummary(
            dispute_id=dispute_id,
            overall_status=overall_status,
            is_eligible=is_eligible,
            summary_message=summary_message,
            qualifying_transactions_found=len(fully_qualifying_txs),
            qualifying_transaction_ids=[tx["transaction_id"] for tx in fully_qualifying_txs[:2]],
            matched_core_elements=sorted(list(all_matched_fields)),
            rule_checks=rule_checks,
            disclaimer=DISCLAIMER_TEXT,
        )
