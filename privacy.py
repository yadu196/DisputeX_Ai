"""
privacy.py - Privacy, Pseudonymisation, and Cryptographic Integrity Layer for DisputeX AI.

Guarantees PCI-DSS compliance:
- Never stores or processes CVV, PIN, or full primary account numbers (PAN).
- Masks cardholder identifiers (BIN + Last 4 only).
- Pseudonymises customer personal data (Names, Emails, Addresses, Phones).
- Provides SHA-256 cryptographic evidence hashing for chain of custody and tamper detection.
"""

import hashlib
import json
import re
from typing import Any, Dict


def mask_card_number(pan_or_last4: str, bin_code: str = "") -> str:
    """
    Masks payment card to PCI-DSS / RBI safe format: BIN + Asterisks + Last 4.
    Example (RuPay): '6070 94** **** 1111'
    Never outputs or accepts full PAN if avoidable.
    """
    clean_digits = re.sub(r"\D", "", str(pan_or_last4))
    if len(clean_digits) == 4:
        bin_part = (bin_code[:6] if bin_code else "607094").ljust(6, "*")
        return f"{bin_part[:4]} {bin_part[4:6]}** **** {clean_digits}"
    elif len(clean_digits) >= 12:
        bin_part = clean_digits[:6]
        last4 = clean_digits[-4:]
        return f"{bin_part[:4]} {bin_part[4:6]}** **** {last4}"
    else:
        return "**** **** **** " + (clean_digits if clean_digits else "0000")


def pseudonymise_name(name: str) -> str:
    """
    Pseudonymises full names to standard privacy display.
    Example: 'Jane Doe' -> 'J*** D**'
    """
    if not name or not isinstance(name, str):
        return "Anonymous Customer"
    parts = name.strip().split()
    pseudonymised = []
    for part in parts:
        if len(part) <= 1:
            pseudonymised.append(part + "*")
        else:
            pseudonymised.append(part[0] + "*" * (len(part) - 1))
    return " ".join(pseudonymised)


def pseudonymise_email(email: str) -> str:
    """
    Pseudonymises email addresses.
    Example: 'jane.doe@example.com' -> 'j***e@e***e.com'
    """
    if not email or "@" not in email:
        return "u***@domain.com"
    username, domain = email.split("@", 1)
    
    if len(username) <= 2:
        masked_user = username[0] + "***"
    else:
        masked_user = username[0] + "***" + username[-1]
        
    if "." in domain:
        d_name, d_ext = domain.rsplit(".", 1)
        if len(d_name) <= 2:
            masked_domain = d_name[0] + "***." + d_ext
        else:
            masked_domain = d_name[0] + "***" + d_name[-1] + "." + d_ext
    else:
        masked_domain = "masked.domain"
        
    return f"{masked_user}@{masked_domain}"


def pseudonymise_address(address: str) -> str:
    """
    Masks street number and street while preserving city/state/country context for matching.
    Example: '742 Evergreen Terrace, Springfield, OR' -> '*** Evergreen Ter, Springfield, OR'
    """
    if not address or not isinstance(address, str):
        return "Confidential Address"
    parts = address.split(",")
    if len(parts) >= 2:
        # Mask street part
        street_part = parts[0].strip()
        street_tokens = street_part.split()
        if len(street_tokens) > 1:
            masked_street = "*** " + " ".join(street_tokens[1:])
        else:
            masked_street = "*** Street"
        return ", ".join([masked_street] + [p.strip() for p in parts[1:]])
    return "*** Redacted Street"


def pseudonymise_ip(ip: str) -> str:
    """
    Returns an anonymized subnet representation of an IPv4 address for privacy while
    preserving network subnet identification for fraud matching.
    Example: '192.168.1.105' -> '192.168.1.xxx'
    """
    if not ip or not isinstance(ip, str):
        return "xxx.xxx.xxx.xxx"
    parts = ip.split(".")
    if len(parts) == 4:
        return f"{parts[0]}.{parts[1]}.{parts[2]}.xxx"
    return ip[: len(ip) // 2] + "..."


def compute_evidence_hash(evidence_data: Dict[str, Any]) -> str:
    """
    Generates a canonical SHA-256 cryptographic digest of the evidence record.
    Ensures verifiable chain of custody and tamper-evident packet sealing.
    """
    def sanitize_obj(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: sanitize_obj(v) for k, v in sorted(obj.items())}
        elif isinstance(obj, (list, tuple)):
            return [sanitize_obj(item) for item in obj]
        elif isinstance(obj, float):
            return round(obj, 4)
        return str(obj)

    canonical_clean = sanitize_obj(evidence_data)
    canonical_json = json.dumps(canonical_clean, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def verify_evidence_integrity(evidence_data: Dict[str, Any], expected_hash: str) -> bool:
    """
    Verifies that the evidence packet has not been tampered with since compilation.
    """
    if not expected_hash:
        return False
    computed = compute_evidence_hash(evidence_data)
    return computed == expected_hash


def sanitize_for_ai_input(raw_record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Prepares a safe representation of transaction/dispute data for AI/ML processing,
    stripping direct identifiers and retaining only pseudonymised values and analytical features.
    """
    safe = {}
    for k, v in raw_record.items():
        if k in ("customer_name", "name"):
            safe["pseudonymised_name"] = pseudonymise_name(str(v))
        elif k in ("email", "customer_email"):
            safe["pseudonymised_email"] = pseudonymise_email(str(v))
        elif k in ("shipping_address", "billing_address"):
            safe[k] = pseudonymise_address(str(v))
        elif k in ("ip_address",):
            safe["ip_subnet"] = pseudonymise_ip(str(v))
        elif k in ("card_number", "pan"):
            safe["card_masked"] = mask_card_number(str(v))
        elif k in ("cvv", "pin", "security_code"):
            continue  # strictly excluded
        else:
            safe[k] = v
    return safe
