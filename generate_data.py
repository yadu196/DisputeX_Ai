"""
generate_data.py - Reproducible Synthetic E-Commerce Dataset Generator for DisputeX AI.

Generates:
- 1,000 Customers
- 5,000 Transactions (spanning 2 years, with synthetic anomalies)
- 5,000 Delivery records
- 200 Curated Disputes partitioned into:
    * Qualifying CE 3.0 cases (~40%)
    * Non-Qualifying cases (~35%)
    * Incomplete evidence cases (~25%)
"""

import os
import random
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, List, Tuple
from faker import Faker
import numpy as np

from database import DEFAULT_DB_PATH, init_database

MERCHANT_ID = "MERCH_NEXUS_RETAIL_01"
REFERENCE_DATE = datetime(2026, 11, 25, 12, 0, 0)
RANDOM_SEED = 42

CATEGORIES = [
    "Electronics",
    "Fashion & Apparel",
    "Home & Living",
    "Beauty & Personal Care",
    "Sports & Outdoors",
    "Digital Goods",
]

CARRIERS = ["FedEx Express", "UPS Ground", "DHL Global", "USPS Priority"]

REASON_CODES = [
    ("10.4", "Visa 10.4 - Other Fraud: Card-Absent Environment"),
    ("10.4", "Visa 10.4 - Other Fraud: Card-Absent Environment"),  # Weighted higher
    ("10.4", "Visa 10.4 - Other Fraud: Card-Absent Environment"),
    ("10.1", "Visa 10.1 - EMV Liability Shift Counterfeit Fraud"),
    ("13.1", "Visa 13.1 - Merchandise / Services Not Received"),
    ("13.3", "Visa 13.3 - Not as Described or Defective Merchandise"),
]


def seed_everything(seed: int = RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    Faker.seed(seed)


def generate_synthetic_dataset(db_path: str = DEFAULT_DB_PATH, verbose: bool = True) -> Dict[str, int]:
    """Generates and writes reproducible synthetic dataset into SQLite database."""
    seed_everything(RANDOM_SEED)
    fake = Faker()

    if verbose:
        print(f"[*] Initializing database schema at: {db_path}")
    init_database(db_path, drop_existing=True)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # 1. Generate 1,000 Customers
    if verbose:
        print("[*] Generating 1,000 synthetic customers...")
    customers = []
    customer_ids = []
    customer_profiles = {}

    for i in range(1, 1001):
        cid = f"CUST_{i:04d}"
        customer_ids.append(cid)
        name = fake.name()
        email = fake.ascii_safe_email()
        phone = fake.phone_number()
        # Account created between 400 and 730 days ago
        days_ago = random.randint(400, 750)
        created_at = (REFERENCE_DATE - timedelta(days=days_ago, hours=random.randint(0, 23))).isoformat()
        risk_tier = random.choices(["LOW", "STANDARD", "HIGH"], weights=[0.70, 0.25, 0.05])[0]

        # Persistent profile anchors for this customer
        base_address = fake.street_address() + ", " + fake.city() + ", " + fake.state_abbr() + " " + fake.zipcode()
        base_ip = fake.ipv4_public()
        base_device = f"DEV_FP_{random.randint(100000, 999999):X}"
        card_bin = random.choice(["411111", "402400", "424242", "453200", "491600"])
        card_last4 = f"{random.randint(1000, 9999)}"

        customer_profiles[cid] = {
            "name": name,
            "email": email,
            "base_address": base_address,
            "base_ip": base_ip,
            "base_device": base_device,
            "card_bin": card_bin,
            "card_last4": card_last4,
            "device_type": random.choice(["iOS Safari", "Android Chrome", "macOS Chrome", "Windows Firefox"]),
        }

        customers.append((cid, name, email, phone, created_at, risk_tier))

    cur.executemany("""
        INSERT INTO customers (customer_id, name, email, phone, account_created_at, risk_tier)
        VALUES (?, ?, ?, ?, ?, ?)
    """, customers)

    # 2. Design the 200 Dispute Cases upfront to ensure rich historical records
    # 200 disputes:
    # ~80 Qualifying (CE 3.0 Qualified): customer must have 2+ transactions in [120, 365] window with matching IP/Device & shipping
    # ~70 Non-Qualifying: missing IP/Device, or outside window, or <2 transactions, or reason code != 10.4
    # ~50 Incomplete Evidence: missing delivery confirmation or missing device fingerprint
    dispute_target_customers = random.sample(customer_ids, 200)
    qualifying_cids = set(dispute_target_customers[:80])
    non_qualifying_cids = set(dispute_target_customers[80:150])
    incomplete_cids = set(dispute_target_customers[150:200])

    transactions = []
    deliveries = []
    disputes = []

    tx_counter = 1
    deliv_counter = 1
    disp_counter = 1

    # For the 200 dispute customers, craft explicit transaction histories
    if verbose:
        print("[*] Generating curated transaction histories for 200 dispute scenarios...")

    for cid in dispute_target_customers:
        prof = customer_profiles[cid]
        # Disputed transaction date: recent, e.g., 5 to 60 days before REFERENCE_DATE
        disp_days_ago = random.randint(5, 60)
        disp_tx_date = REFERENCE_DATE - timedelta(days=disp_days_ago, hours=random.randint(1, 20))
        disp_tx_id = f"TXN_{tx_counter:05d}"
        tx_counter += 1

        if cid in qualifying_cids:
            # Case 1: Qualifying CE 3.0
            # Disputed transaction has base IP, base device, base shipping, card details
            amount = round(random.uniform(75.0, 480.0), 2)
            category = random.choice(CATEGORIES)
            is_anomaly = 1 if random.random() < 0.15 else 0
            anomaly_label = "Unusual high amount for category" if is_anomaly else "Normal"

            transactions.append((
                disp_tx_id, cid, MERCHANT_ID, amount, "USD", disp_tx_date.isoformat(),
                "Credit Card", "Visa", prof["card_bin"], prof["card_last4"],
                prof["base_ip"], prof["base_device"], prof["device_type"],
                prof["base_address"], prof["base_address"], category, "DISPUTED",
                is_anomaly, anomaly_label
            ))

            # Delivery record: fully delivered with proof
            deliv_id = f"DEL_{deliv_counter:05d}"
            deliv_counter += 1
            deliv_date = disp_tx_date + timedelta(days=2, hours=4)
            carrier = random.choice(CARRIERS)
            tracking = f"TRK{random.randint(10000000, 99999999)}"
            proof_url = f"https://proof.disputex.internal/signatures/{tracking}.png"
            deliveries.append((
                deliv_id, disp_tx_id, carrier, tracking, "DELIVERED",
                deliv_date.isoformat(), 1, proof_url
            ))

            # Create the Dispute: Reason 10.4
            disp_id = f"DSP_{disp_counter:04d}"
            disp_counter += 1
            dispute_filed_date = disp_tx_date + timedelta(days=random.randint(7, 21))
            disputes.append((
                disp_id, disp_tx_id, "10.4", "Visa 10.4 - Other Fraud: Card-Absent Environment",
                amount, dispute_filed_date.isoformat(), "OPEN", "QUALIFIED",
                round(random.uniform(0.12, 0.38), 2), None, None, datetime.now().isoformat()
            ))

            # Generate exactly 2-3 historical qualifying transactions in [120, 365] days window
            # Both must match core elements: base_ip OR base_device, and shipping/address
            hist_offsets = [random.randint(130, 200), random.randint(220, 340)]
            for offset_days in hist_offsets:
                h_tx_id = f"TXN_{tx_counter:05d}"
                tx_counter += 1
                h_date = disp_tx_date - timedelta(days=offset_days, hours=random.randint(1, 12))
                h_amt = round(random.uniform(40.0, 350.0), 2)
                
                # Ensure core elements match (IP, Device, Address)
                transactions.append((
                    h_tx_id, cid, MERCHANT_ID, h_amt, "USD", h_date.isoformat(),
                    "Credit Card", "Visa", prof["card_bin"], prof["card_last4"],
                    prof["base_ip"], prof["base_device"], prof["device_type"],
                    prof["base_address"], prof["base_address"], random.choice(CATEGORIES), "SETTLED",
                    0, "Normal"
                ))

                h_deliv_id = f"DEL_{deliv_counter:05d}"
                deliv_counter += 1
                deliveries.append((
                    h_deliv_id, h_tx_id, random.choice(CARRIERS), f"TRK{random.randint(10000000, 99999999)}",
                    "DELIVERED", (h_date + timedelta(days=3)).isoformat(), 1,
                    f"https://proof.disputex.internal/signatures/{h_tx_id}.png"
                ))

        elif cid in non_qualifying_cids:
            # Case 2: Non-Qualifying CE 3.0
            # Fail reasons vary:
            # - Subtype A: Reason code is 13.1 (Merchandise Not Received) or 10.1 instead of 10.4
            # - Subtype B: Prior transactions are outside 120-365d window (e.g., 45 days ago)
            # - Subtype C: IP and Device ID do NOT match (purchased from foreign VPN/proxy and new device)
            subtype = random.choice(["wrong_reason", "outside_window", "mismatched_elements", "prior_fraud"])
            amount = round(random.uniform(85.0, 850.0), 2)
            category = random.choice(CATEGORIES)

            if subtype == "mismatched_elements":
                curr_ip = fake.ipv4_public()
                curr_device = f"DEV_FP_UNKNOWN_{random.randint(1000, 9999)}"
                curr_shipping = fake.street_address() + ", " + fake.city() + ", CA 90210"
                is_anomaly = 1
                anomaly_label = "Mismatched device & new IP subnet"
            else:
                curr_ip = prof["base_ip"]
                curr_device = prof["base_device"]
                curr_shipping = prof["base_address"]
                is_anomaly = 1 if amount > 500 else 0
                anomaly_label = "High ticket amount" if is_anomaly else "Normal"

            transactions.append((
                disp_tx_id, cid, MERCHANT_ID, amount, "USD", disp_tx_date.isoformat(),
                "Credit Card", "Visa", prof["card_bin"], prof["card_last4"],
                curr_ip, curr_device, prof["device_type"],
                curr_shipping, prof["base_address"], category, "DISPUTED",
                is_anomaly, anomaly_label
            ))

            deliv_id = f"DEL_{deliv_counter:05d}"
            deliv_counter += 1
            deliveries.append((
                deliv_id, disp_tx_id, random.choice(CARRIERS), f"TRK{random.randint(10000000, 99999999)}",
                "DELIVERED", (disp_tx_date + timedelta(days=2)).isoformat(), 1,
                f"https://proof.disputex.internal/signatures/{disp_tx_id}.png"
            ))

            disp_id = f"DSP_{disp_counter:04d}"
            disp_counter += 1

            if subtype == "wrong_reason":
                rcode, rdesc = "13.1", "Visa 13.1 - Merchandise / Services Not Received"
            else:
                rcode, rdesc = "10.4", "Visa 10.4 - Other Fraud: Card-Absent Environment"

            disputes.append((
                disp_id, disp_tx_id, rcode, rdesc,
                amount, (disp_tx_date + timedelta(days=10)).isoformat(), "OPEN", "NOT_QUALIFIED",
                round(random.uniform(0.45, 0.88), 2), None, None, datetime.now().isoformat()
            ))

            # Historical transactions for this non-qualifying case
            if subtype == "outside_window":
                # Put transactions only 30-70 days ago (violates 120-day rule)
                offsets = [random.randint(30, 60), random.randint(65, 85)]
            elif subtype == "prior_fraud":
                # Put transaction in window, but marked as prior dispute
                offsets = [random.randint(140, 220), random.randint(250, 320)]
            else:
                # Normal offsets, but elements didn't match
                offsets = [random.randint(150, 280), random.randint(290, 350)]

            for idx, offset_days in enumerate(offsets):
                h_tx_id = f"TXN_{tx_counter:05d}"
                tx_counter += 1
                h_date = disp_tx_date - timedelta(days=offset_days, hours=random.randint(1, 12))
                h_amt = round(random.uniform(30.0, 250.0), 2)
                h_status = "DISPUTED" if (subtype == "prior_fraud" and idx == 0) else "SETTLED"

                transactions.append((
                    h_tx_id, cid, MERCHANT_ID, h_amt, "USD", h_date.isoformat(),
                    "Credit Card", "Visa", prof["card_bin"], prof["card_last4"],
                    prof["base_ip"], prof["base_device"], prof["device_type"],
                    prof["base_address"], prof["base_address"], random.choice(CATEGORIES), h_status,
                    0, "Normal"
                ))

                h_deliv_id = f"DEL_{deliv_counter:05d}"
                deliv_counter += 1
                deliveries.append((
                    h_deliv_id, h_tx_id, random.choice(CARRIERS), f"TRK{random.randint(10000000, 99999999)}",
                    "DELIVERED", (h_date + timedelta(days=2)).isoformat(), 1,
                    f"https://proof.disputex.internal/signatures/{h_tx_id}.png"
                ))

        else:
            # Case 3: Incomplete Evidence
            # Missing delivery proof (status = 'UNCONFIRMED', signature = 0) OR missing device fingerprint
            is_missing_device = random.choice([True, False])
            device_val = None if is_missing_device else prof["base_device"]
            amount = round(random.uniform(90.0, 420.0), 2)
            category = random.choice(CATEGORIES)

            transactions.append((
                disp_tx_id, cid, MERCHANT_ID, amount, "USD", disp_tx_date.isoformat(),
                "Credit Card", "Visa", prof["card_bin"], prof["card_last4"],
                prof["base_ip"], device_val, prof["device_type"] if device_val else None,
                prof["base_address"], prof["base_address"], category, "DISPUTED",
                0, "Normal"
            ))

            deliv_id = f"DEL_{deliv_counter:05d}"
            deliv_counter += 1
            # Incomplete delivery proof
            deliveries.append((
                deliv_id, disp_tx_id, random.choice(CARRIERS), "",
                "UNCONFIRMED", None, 0, None
            ))

            disp_id = f"DSP_{disp_counter:04d}"
            disp_counter += 1
            disputes.append((
                disp_id, disp_tx_id, "10.4", "Visa 10.4 - Other Fraud: Card-Absent Environment",
                amount, (disp_tx_date + timedelta(days=12)).isoformat(), "OPEN", "INCOMPLETE_EVIDENCE",
                round(random.uniform(0.35, 0.65), 2), None, None, datetime.now().isoformat()
            ))

            # Only 1 historical transaction or missing delivery on historical
            h_tx_id = f"TXN_{tx_counter:05d}"
            tx_counter += 1
            h_date = disp_tx_date - timedelta(days=180, hours=random.randint(1, 10))
            transactions.append((
                h_tx_id, cid, MERCHANT_ID, 110.0, "USD", h_date.isoformat(),
                "Credit Card", "Visa", prof["card_bin"], prof["card_last4"],
                prof["base_ip"], None, None,
                prof["base_address"], prof["base_address"], "Electronics", "SETTLED",
                0, "Normal"
            ))

            h_deliv_id = f"DEL_{deliv_counter:05d}"
            deliv_counter += 1
            deliveries.append((
                h_deliv_id, h_tx_id, "DHL Global", "", "UNCONFIRMED", None, 0, None
            ))

    # 3. Fill the remaining quota to reach exactly 5,000 transactions across the 1,000 customers
    remaining_tx_target = 5000 - len(transactions)
    if verbose:
        print(f"[*] Generating {remaining_tx_target} additional standard transactions across customer base...")

    for _ in range(remaining_tx_target):
        cid = random.choice(customer_ids)
        prof = customer_profiles[cid]
        tx_id = f"TXN_{tx_counter:05d}"
        tx_counter += 1

        days_ago = random.randint(1, 720)
        tx_date = REFERENCE_DATE - timedelta(days=days_ago, hours=random.randint(0, 23), minutes=random.randint(0, 59))

        # Synthetic anomaly injection (~7% of general population)
        is_anomaly = 1 if random.random() < 0.07 else 0
        if is_anomaly:
            anomaly_type = random.choice(["EXTREME_AMOUNT", "NEW_IP_MISMATCH", "UNUSUAL_HOUR"])
            if anomaly_type == "EXTREME_AMOUNT":
                amount = round(random.uniform(950.0, 4800.0), 2)
                anomaly_label = "Extreme ticket value anomaly"
                ip = prof["base_ip"]
                dev = prof["base_device"]
                ship = prof["base_address"]
            elif anomaly_type == "NEW_IP_MISMATCH":
                amount = round(random.uniform(80.0, 350.0), 2)
                anomaly_label = "Foreign proxy IP and device mismatch"
                ip = fake.ipv4_public()
                dev = f"DEV_ROGUE_{random.randint(1000, 9999)}"
                ship = fake.street_address() + ", New York, NY 10001"
            else:
                amount = round(random.uniform(150.0, 600.0), 2)
                anomaly_label = "High velocity off-hours burst"
                ip = prof["base_ip"]
                dev = prof["base_device"]
                ship = prof["base_address"]
        else:
            amount = round(float(np.random.gamma(shape=3.0, scale=35.0)), 2)
            amount = max(9.99, min(amount, 650.0))
            anomaly_label = "Normal"
            ip = prof["base_ip"]
            dev = prof["base_device"]
            ship = prof["base_address"]

        card_network = random.choices(["Visa", "Mastercard", "Amex"], weights=[0.75, 0.20, 0.05])[0]
        cat = random.choice(CATEGORIES)

        transactions.append((
            tx_id, cid, MERCHANT_ID, amount, "USD", tx_date.isoformat(),
            "Credit Card", card_network, prof["card_bin"], prof["card_last4"],
            ip, dev, prof["device_type"], ship, prof["base_address"],
            cat, "SETTLED", is_anomaly, anomaly_label
        ))

        deliv_id = f"DEL_{deliv_counter:05d}"
        deliv_counter += 1
        carrier = random.choice(CARRIERS)
        tracking = f"TRK{random.randint(10000000, 99999999)}"
        deliv_date = (tx_date + timedelta(days=random.randint(1, 4))).isoformat()
        sig = 1 if amount > 150 else 0
        proof = f"https://proof.disputex.internal/signatures/{tracking}.png" if sig else None

        deliveries.append((
            deliv_id, tx_id, carrier, tracking, "DELIVERED", deliv_date, sig, proof
        ))

    # Commit all records in bulk transactions
    cur.executemany("""
        INSERT INTO transactions (
            transaction_id, customer_id, merchant_id, amount, currency, timestamp,
            payment_method, card_network, card_bin, card_last4,
            ip_address, device_id, device_type, shipping_address, billing_address,
            item_category, status, is_synthetic_anomaly, anomaly_label
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, transactions)

    cur.executemany("""
        INSERT INTO deliveries (
            delivery_id, transaction_id, carrier, tracking_number,
            delivery_status, delivered_at, signature_present, proof_url
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, deliveries)

    cur.executemany("""
        INSERT INTO disputes (
            dispute_id, transaction_id, reason_code, reason_description,
            dispute_amount, dispute_date, status, ce3_eligibility_status,
            ml_anomaly_score, evidence_compiled_at, evidence_hash, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, disputes)

    conn.commit()
    conn.close()

    from redressal_engine import seed_synthetic_complaints
    complaints_count = seed_synthetic_complaints(db_path=db_path, count=120, force=True)

    result = {
        "customers": len(customers),
        "transactions": len(transactions),
        "deliveries": len(deliveries),
        "disputes": len(disputes),
        "complaints": complaints_count,
        "qualifying": len(qualifying_cids),
        "non_qualifying": len(non_qualifying_cids),
        "incomplete": len(incomplete_cids),
    }

    if verbose:
        print("[✓] Synthetic dataset generated successfully:")
        for k, v in result.items():
            print(f"    - {k}: {v}")

    return result


if __name__ == "__main__":
    generate_synthetic_dataset(DEFAULT_DB_PATH, verbose=True)
