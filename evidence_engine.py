"""
evidence_engine.py - Automated Merchant Evidence Synthesis & Core Element Matching for DisputeX AI.

Retrieves and correlates:
- Disputed transaction attributes
- Customer profile & identity anchors
- Fulfillment and proof of delivery
- Historical transactions for the same customer
- Core element cross-matching (IP, Device ID, Shipping, Account Identity)
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from database import (
    DEFAULT_DB_PATH,
    get_customer_historical_transactions,
    get_dispute_by_id,
)
from privacy import sanitize_for_ai_input


def normalize_string(val: Optional[str]) -> str:
    """Helper to normalize strings for comparison."""
    if not val:
        return ""
    return " ".join(str(val).strip().lower().split())


def compare_ip_addresses(ip1: Optional[str], ip2: Optional[str]) -> Dict[str, Any]:
    """Compares two IPv4 addresses for exact and subnet (/24) matches."""
    if not ip1 or not ip2:
        return {"matched": False, "match_type": "NONE"}
    ip1 = ip1.strip()
    ip2 = ip2.strip()
    if ip1 == ip2:
        return {"matched": True, "match_type": "EXACT"}
    # Subnet check (first 3 octets)
    p1 = ip1.split(".")
    p2 = ip2.split(".")
    if len(p1) == 4 and len(p2) == 4 and p1[:3] == p2[:3]:
        return {"matched": True, "match_type": "SUBNET_24"}
    return {"matched": False, "match_type": "NONE"}


def compare_devices(dev1: Optional[str], dev2: Optional[str]) -> Dict[str, Any]:
    """Compares device fingerprints for exact match."""
    if not dev1 or not dev2:
        return {"matched": False, "match_type": "NONE"}
    dev1 = dev1.strip()
    dev2 = dev2.strip()
    if dev1 == dev2 and len(dev1) >= 4:
        return {"matched": True, "match_type": "EXACT"}
    return {"matched": False, "match_type": "NONE"}


def compare_shipping_addresses(addr1: Optional[str], addr2: Optional[str]) -> Dict[str, Any]:
    """Compares shipping addresses for exact and normalized equality."""
    n1 = normalize_string(addr1)
    n2 = normalize_string(addr2)
    if not n1 or not n2:
        return {"matched": False, "match_type": "NONE"}
    if n1 == n2:
        return {"matched": True, "match_type": "EXACT"}
    return {"matched": False, "match_type": "NONE"}


class EvidenceEngine:
    """Core evidence aggregator for chargeback disputes."""

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path

    def compile_evidence_bundle(self, dispute_id: str) -> Optional[Dict[str, Any]]:
        """
        Gathers complete context for a dispute, correlates historical transactions,
        and scores data element matches against the disputed event.
        """
        dispute_record = get_dispute_by_id(dispute_id, self.db_path)
        if not dispute_record:
            return None

        customer_id = dispute_record["customer_id"]
        disp_tx_timestamp = dispute_record["tx_timestamp"]
        disp_dt = datetime.fromisoformat(disp_tx_timestamp)

        # Retrieve all historical transactions before disputed transaction
        raw_history = get_customer_historical_transactions(
            customer_id=customer_id,
            before_timestamp=disp_tx_timestamp,
            db_path=self.db_path,
        )

        evaluated_history: List[Dict[str, Any]] = []

        for h_tx in raw_history:
            h_dt = datetime.fromisoformat(h_tx["timestamp"])
            days_delta = (disp_dt - h_dt).total_seconds() / 86400.0

            ip_res = compare_ip_addresses(dispute_record["ip_address"], h_tx.get("ip_address"))
            dev_res = compare_devices(dispute_record["device_id"], h_tx.get("device_id"))
            ship_res = compare_shipping_addresses(
                dispute_record["shipping_address"], h_tx.get("shipping_address")
            )
            # Account match is true since both belong to same authenticated customer
            account_match = True

            matched_elements = []
            if ip_res["matched"]:
                matched_elements.append(f"IP_ADDRESS ({ip_res['match_type']})")
            if dev_res["matched"]:
                matched_elements.append(f"DEVICE_ID ({dev_res['match_type']})")
            if ship_res["matched"]:
                matched_elements.append("SHIPPING_ADDRESS")
            if account_match:
                matched_elements.append("USER_ACCOUNT_ID")

            # Check if at least one device or IP matched
            has_device_or_ip_match = ip_res["matched"] or dev_res["matched"]
            core_match_count = len(matched_elements)

            # Check delivery proof
            delivery_status = h_tx.get("delivery_status") or "UNKNOWN"
            is_delivered = delivery_status.upper() == "DELIVERED"
            has_prior_fraud = (h_tx.get("dispute_count") or 0) > 0 or h_tx.get("status") == "DISPUTED"

            evaluated_history.append({
                "transaction_id": h_tx["transaction_id"],
                "merchant_id": h_tx["merchant_id"],
                "amount": h_tx["amount"],
                "currency": h_tx["currency"],
                "timestamp": h_tx["timestamp"],
                "days_prior": round(days_delta, 1),
                "in_ce3_window": 120.0 <= days_delta <= 365.0,
                "status": h_tx.get("status", "SETTLED"),
                "has_prior_fraud": has_prior_fraud,
                "ip_address": h_tx.get("ip_address"),
                "device_id": h_tx.get("device_id"),
                "shipping_address": h_tx.get("shipping_address"),
                "delivery_status": delivery_status,
                "tracking_number": h_tx.get("tracking_number"),
                "signature_present": h_tx.get("signature_present", 0),
                "ip_match": ip_res,
                "device_match": dev_res,
                "shipping_match": ship_res,
                "account_match": account_match,
                "matched_elements": matched_elements,
                "core_match_count": core_match_count,
                "has_device_or_ip_match": has_device_or_ip_match,
                "is_delivered": is_delivered,
            })

        # Separate candidates falling in the 120-365 day window
        candidate_matches = [
            h for h in evaluated_history
            if h["in_ce3_window"] and not h["has_prior_fraud"] and h["is_delivered"]
        ]

        bundle = {
            "dispute_id": dispute_id,
            "compilation_timestamp": datetime.now().isoformat(),
            "disputed_case": dispute_record,
            "historical_evaluations": evaluated_history,
            "candidate_matches": candidate_matches,
            "total_historical_count": len(evaluated_history),
            "total_candidates_in_window": len(candidate_matches),
            "ai_safe_summary": sanitize_for_ai_input(dispute_record),
        }

        return bundle
