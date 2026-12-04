"""
generate_data.py - Reproducible Synthetic Indian E-Commerce Dataset Generator for DisputeX AI.

Generates:
- 1,000 Indian Customers (Faker en_IN)
- 5,000 RuPay / Indian Card Transactions (INR, spanning 2 years, with synthetic anomalies)
- 5,000 Indian Courier Delivery records
- 200 Curated RuPay Disputes partitioned into:
    * Qualifying CE 3.0-Inspired cases (~40%)
    * Non-Qualifying cases (~35%)
    * Incomplete evidence cases (~25%)
- 120 Customer Redressal Complaints linked to SQLite transactions/disputes
"""

import random
import sqlite3
from datetime import datetime, timedelta
from typing import Dict
from faker import Faker
import numpy as np

from database import DEFAULT_DB_PATH, init_database

MERCHANT_ID = "MERCH_BHARAT_KART_01"
REFERENCE_DATE = datetime(2026, 11, 25, 12, 0, 0)
RANDOM_SEED = 42

CATEGORIES = [
    "Electronics & Mobiles",
    "Fashion & Ethnic Wear",
    "Home & Kitchen",
    "Beauty & Personal Care",
    "Sports & Fitness",
    "Digital Subscriptions",
]

CARRIERS = [
    "Blue Dart Express",
    "Delhivery Surface",
    "DTDC Courier",
    "India Post Speed Post",
    "Ecom Express",
]

RUPAY_BINS = ["607094", "652150", "652200", "607100", "608001"]

REASON_CODES = [
    ("RUPAY-CNP", "RuPay CNP - Unauthorized E-Commerce / Card-Not-Present Fraud"),
    ("RUPAY-CNP", "RuPay CNP - Unauthorized E-Commerce / Card-Not-Present Fraud"),
    ("RUPAY-CNP", "RuPay CNP - Unauthorized E-Commerce / Card-Not-Present Fraud"),
    ("RUPAY-EMV", "RuPay EMV - Card-Present Counterfeit / Liability Shift"),
    ("RUPAY-NR", "RuPay NR - Goods / Merchandise Not Received"),
    ("RUPAY-ND", "RuPay ND - Defective or Not as Described Merchandise"),
]


def seed_everything(seed: int = RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    Faker.seed(seed)


INDIAN_FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Reyansh", "Mohammed", "Sai",
    "Arnav", "Ayaan", "Krishna", "Ishaan", "Shaurya", "Atharv", "Pranav", "Rohan",
    "Siddharth", "Vikram", "Rahul", "Karthik", "Nikhil", "Varun", "Kunal", "Amit",
    "Rajesh", "Suresh", "Ananya", "Diya", "Aadhya", "Pari", "Saanvi", "Myra",
    "Aarohi", "Anika", "Navya", "Kavya", "Priya", "Sneha", "Neha", "Pooja",
    "Ishita", "Meera", "Niharika", "Shreya", "Tanvi", "Riya", "Aditi", "Nandini",
    "Divya", "Kriti", "Swati", "Sakshi", "Yash", "Harsh", "Manish", "Gaurav",
]

INDIAN_LAST_NAMES = [
    "Sharma", "Verma", "Gupta", "Patel", "Singh", "Kumar", "Nair", "Iyer",
    "Menon", "Reddy", "Rao", "Kulkarni", "Deshmukh", "Joshi", "Agarwal", "Bansal",
    "Malhotra", "Kapoor", "Chopra", "Mehta", "Shah", "Chatterjee", "Banerjee",
    "Mukherjee", "Bose", "Das", "Mishra", "Tiwari", "Pandey", "Yadav", "Chauhan",
    "Rathore", "Thakur", "Saxena", "Srivastava", "Sinha", "Jain", "Mittal", "Pillai",
    "Krishnan", "Subramanian", "Bhat", "Hegde", "Kamat", "Gowda", "Shetty",
]

INDIAN_EMAIL_DOMAINS = ["gmail.com", "yahoo.co.in", "outlook.in", "rediffmail.com"]


def _generate_indian_identity(idx: int) -> tuple:
    first = random.choice(INDIAN_FIRST_NAMES)
    last = random.choice(INDIAN_LAST_NAMES)
    full_name = f"{first} {last}"
    domain = random.choice(INDIAN_EMAIL_DOMAINS)
    email = f"{first.lower()}.{last.lower()}{idx % 97 if idx % 3 == 0 else ''}@{domain}"
    return full_name, email


def _format_indian_address(fake: Faker) -> str:
    city = random.choice([
        ("Bengaluru", "KA", "560038"),
        ("Mumbai", "MH", "400050"),
        ("New Delhi", "DL", "110016"),
        ("Hyderabad", "TS", "500081"),
        ("Pune", "MH", "411004"),
        ("Chennai", "TN", "600020"),
        ("Kolkata", "WB", "700019"),
        ("Ahmedabad", "GJ", "380015"),
        ("Jaipur", "RJ", "302001"),
        ("Lucknow", "UP", "226001"),
    ])
    localities = [
        "MG Road", "Indiranagar 2nd Stage", "Bandra West", "Koramangala 4th Block",
        "Hauz Khas Enclave", "Jubilee Hills", "Kothrud", "Adyar Main Road",
        "Park Street", "Navrangpura", "Malviya Nagar", "Gomti Nagar",
    ]
    house_no = random.randint(12, 480)
    return f"Flat {house_no}, {random.choice(localities)}, {city[0]}, {city[1]} {city[2]}"


def generate_synthetic_dataset(db_path: str = DEFAULT_DB_PATH, verbose: bool = True) -> Dict[str, int]:
    """Generates and writes reproducible Indian RuPay e-commerce synthetic dataset into SQLite."""
    seed_everything(RANDOM_SEED)
    fake = Faker("en_IN")

    if verbose:
        print(f"[*] Initializing database schema at: {db_path}")
    init_database(db_path, drop_existing=True)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # 1. Generate 1,000 Indian Customers
    if verbose:
        print("[*] Generating 1,000 synthetic Indian customers...")
    customers = []
    customer_ids = []
    customer_profiles = {}

    for i in range(1, 1001):
        cid = f"CUST_{i:04d}"
        customer_ids.append(cid)
        name, email = _generate_indian_identity(i)
        phone = f"+91 {random.randint(70000, 99999)} {random.randint(10000, 99999)}"
        days_ago = random.randint(400, 750)
        created_at = (REFERENCE_DATE - timedelta(days=days_ago, hours=random.randint(0, 23))).isoformat()
        risk_tier = random.choices(["LOW", "STANDARD", "HIGH"], weights=[0.70, 0.25, 0.05])[0]

        base_address = _format_indian_address(fake)
        base_ip = fake.ipv4_public()
        base_device = f"DEV_IN_{random.randint(100000, 999999):X}"
        card_bin = random.choice(RUPAY_BINS)
        card_last4 = f"{random.randint(1000, 9999)}"

        customer_profiles[cid] = {
            "name": name,
            "email": email,
            "base_address": base_address,
            "base_ip": base_ip,
            "base_device": base_device,
            "card_bin": card_bin,
            "card_last4": card_last4,
            "device_type": random.choice(["Android Chrome", "iOS Safari", "Windows Edge", "macOS Chrome"]),
        }

        customers.append((cid, name, email, phone, created_at, risk_tier))

    cur.executemany("""
        INSERT INTO customers (customer_id, name, email, phone, account_created_at, risk_tier)
        VALUES (?, ?, ?, ?, ?, ?)
    """, customers)

    # 2. Design 200 RuPay Dispute Cases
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

    if verbose:
        print("[*] Generating curated RuPay transaction histories for 200 dispute scenarios...")

    for cid in dispute_target_customers:
        prof = customer_profiles[cid]
        disp_days_ago = random.randint(5, 60)
        disp_tx_date = REFERENCE_DATE - timedelta(days=disp_days_ago, hours=random.randint(1, 20))
        disp_tx_id = f"TXN_{tx_counter:05d}"
        tx_counter += 1

        if cid in qualifying_cids:
            # Case 1: Qualifying CE 3.0-Inspired RuPay CNP
            amount = round(random.uniform(1800.0, 18500.0), 2)
            category = random.choice(CATEGORIES)
            is_anomaly = 1 if random.random() < 0.15 else 0
            anomaly_label = "Unusual high amount for category" if is_anomaly else "Normal"

            transactions.append((
                disp_tx_id, cid, MERCHANT_ID, amount, "INR", disp_tx_date.isoformat(),
                "RuPay Card", "RuPay", prof["card_bin"], prof["card_last4"],
                prof["base_ip"], prof["base_device"], prof["device_type"],
                prof["base_address"], prof["base_address"], category, "DISPUTED",
                is_anomaly, anomaly_label
            ))

            deliv_id = f"DEL_{deliv_counter:05d}"
            deliv_counter += 1
            deliv_date = disp_tx_date + timedelta(days=2, hours=4)
            carrier = random.choice(CARRIERS)
            tracking = f"AWB{random.randint(10000000, 99999999)}"
            proof_url = f"https://proof.disputex.internal/pod/{tracking}.png"
            deliveries.append((
                deliv_id, disp_tx_id, carrier, tracking, "DELIVERED",
                deliv_date.isoformat(), 1, proof_url
            ))

            disp_id = f"DSP_{disp_counter:04d}"
            disp_counter += 1
            dispute_filed_date = disp_tx_date + timedelta(days=random.randint(7, 21))
            disputes.append((
                disp_id, disp_tx_id, "RUPAY-CNP", "RuPay CNP - Unauthorized E-Commerce / Card-Not-Present Fraud",
                amount, dispute_filed_date.isoformat(), "OPEN", "QUALIFIED",
                round(random.uniform(0.12, 0.38), 2), None, None, datetime.now().isoformat()
            ))

            hist_offsets = [random.randint(130, 200), random.randint(220, 340)]
            for offset_days in hist_offsets:
                h_tx_id = f"TXN_{tx_counter:05d}"
                tx_counter += 1
                h_date = disp_tx_date - timedelta(days=offset_days, hours=random.randint(1, 12))
                h_amt = round(random.uniform(950.0, 12000.0), 2)

                transactions.append((
                    h_tx_id, cid, MERCHANT_ID, h_amt, "INR", h_date.isoformat(),
                    "RuPay Card", "RuPay", prof["card_bin"], prof["card_last4"],
                    prof["base_ip"], prof["base_device"], prof["device_type"],
                    prof["base_address"], prof["base_address"], random.choice(CATEGORIES), "SETTLED",
                    0, "Normal"
                ))

                h_deliv_id = f"DEL_{deliv_counter:05d}"
                deliv_counter += 1
                deliveries.append((
                    h_deliv_id, h_tx_id, random.choice(CARRIERS), f"AWB{random.randint(10000000, 99999999)}",
                    "DELIVERED", (h_date + timedelta(days=3)).isoformat(), 1,
                    f"https://proof.disputex.internal/pod/{h_tx_id}.png"
                ))

        elif cid in non_qualifying_cids:
            # Case 2: Non-Qualifying
            subtype = random.choice(["wrong_reason", "outside_window", "mismatched_elements", "prior_fraud"])
            amount = round(random.uniform(2200.0, 32000.0), 2)
            category = random.choice(CATEGORIES)

            if subtype == "mismatched_elements":
                curr_ip = fake.ipv4_public()
                curr_device = f"DEV_IN_UNKNOWN_{random.randint(1000, 9999)}"
                curr_shipping = _format_indian_address(fake)
                is_anomaly = 1
                anomaly_label = "Mismatched device & new IP subnet"
            else:
                curr_ip = prof["base_ip"]
                curr_device = prof["base_device"]
                curr_shipping = prof["base_address"]
                is_anomaly = 1 if amount > 20000 else 0
                anomaly_label = "High ticket amount" if is_anomaly else "Normal"

            transactions.append((
                disp_tx_id, cid, MERCHANT_ID, amount, "INR", disp_tx_date.isoformat(),
                "RuPay Card", "RuPay", prof["card_bin"], prof["card_last4"],
                curr_ip, curr_device, prof["device_type"],
                curr_shipping, prof["base_address"], category, "DISPUTED",
                is_anomaly, anomaly_label
            ))

            deliv_id = f"DEL_{deliv_counter:05d}"
            deliv_counter += 1
            deliveries.append((
                deliv_id, disp_tx_id, random.choice(CARRIERS), f"AWB{random.randint(10000000, 99999999)}",
                "DELIVERED", (disp_tx_date + timedelta(days=2)).isoformat(), 1,
                f"https://proof.disputex.internal/pod/{disp_tx_id}.png"
            ))

            disp_id = f"DSP_{disp_counter:04d}"
            disp_counter += 1

            if subtype == "wrong_reason":
                rcode, rdesc = "RUPAY-NR", "RuPay NR - Goods / Merchandise Not Received"
            else:
                rcode, rdesc = "RUPAY-CNP", "RuPay CNP - Unauthorized E-Commerce / Card-Not-Present Fraud"

            disputes.append((
                disp_id, disp_tx_id, rcode, rdesc,
                amount, (disp_tx_date + timedelta(days=10)).isoformat(), "OPEN", "NOT_QUALIFIED",
                round(random.uniform(0.45, 0.88), 2), None, None, datetime.now().isoformat()
            ))

            if subtype == "outside_window":
                offsets = [random.randint(30, 60), random.randint(65, 85)]
            elif subtype == "prior_fraud":
                offsets = [random.randint(140, 220), random.randint(250, 320)]
            else:
                offsets = [random.randint(150, 280), random.randint(290, 350)]

            for idx, offset_days in enumerate(offsets):
                h_tx_id = f"TXN_{tx_counter:05d}"
                tx_counter += 1
                h_date = disp_tx_date - timedelta(days=offset_days, hours=random.randint(1, 12))
                h_amt = round(random.uniform(800.0, 9500.0), 2)
                h_status = "DISPUTED" if (subtype == "prior_fraud" and idx == 0) else "SETTLED"

                transactions.append((
                    h_tx_id, cid, MERCHANT_ID, h_amt, "INR", h_date.isoformat(),
                    "RuPay Card", "RuPay", prof["card_bin"], prof["card_last4"],
                    prof["base_ip"], prof["base_device"], prof["device_type"],
                    prof["base_address"], prof["base_address"], random.choice(CATEGORIES), h_status,
                    0, "Normal"
                ))

                h_deliv_id = f"DEL_{deliv_counter:05d}"
                deliv_counter += 1
                deliveries.append((
                    h_deliv_id, h_tx_id, random.choice(CARRIERS), f"AWB{random.randint(10000000, 99999999)}",
                    "DELIVERED", (h_date + timedelta(days=2)).isoformat(), 1,
                    f"https://proof.disputex.internal/pod/{h_tx_id}.png"
                ))

        else:
            # Case 3: Incomplete Evidence
            is_missing_device = random.choice([True, False])
            device_val = None if is_missing_device else prof["base_device"]
            amount = round(random.uniform(2500.0, 16000.0), 2)
            category = random.choice(CATEGORIES)

            transactions.append((
                disp_tx_id, cid, MERCHANT_ID, amount, "INR", disp_tx_date.isoformat(),
                "RuPay Card", "RuPay", prof["card_bin"], prof["card_last4"],
                prof["base_ip"], device_val, prof["device_type"] if device_val else None,
                prof["base_address"], prof["base_address"], category, "DISPUTED",
                0, "Normal"
            ))

            deliv_id = f"DEL_{deliv_counter:05d}"
            deliv_counter += 1
            deliveries.append((
                deliv_id, disp_tx_id, random.choice(CARRIERS), "",
                "UNCONFIRMED", None, 0, None
            ))

            disp_id = f"DSP_{disp_counter:04d}"
            disp_counter += 1
            disputes.append((
                disp_id, disp_tx_id, "RUPAY-CNP", "RuPay CNP - Unauthorized E-Commerce / Card-Not-Present Fraud",
                amount, (disp_tx_date + timedelta(days=12)).isoformat(), "OPEN", "INCOMPLETE_EVIDENCE",
                round(random.uniform(0.35, 0.65), 2), None, None, datetime.now().isoformat()
            ))

            h_tx_id = f"TXN_{tx_counter:05d}"
            tx_counter += 1
            h_date = disp_tx_date - timedelta(days=180, hours=random.randint(1, 10))
            transactions.append((
                h_tx_id, cid, MERCHANT_ID, 3499.0, "INR", h_date.isoformat(),
                "RuPay Card", "RuPay", prof["card_bin"], prof["card_last4"],
                prof["base_ip"], None, None,
                prof["base_address"], prof["base_address"], "Electronics & Mobiles", "SETTLED",
                0, "Normal"
            ))

            h_deliv_id = f"DEL_{deliv_counter:05d}"
            deliv_counter += 1
            deliveries.append((
                h_deliv_id, h_tx_id, "Delhivery Surface", "", "UNCONFIRMED", None, 0, None
            ))

    # 3. Fill remaining quota to reach 5,000 transactions (sample non-dispute customers to preserve exact cohort rules)
    dispute_target_set = set(dispute_target_customers)
    non_dispute_customer_ids = [c for c in customer_ids if c not in dispute_target_set]
    remaining_tx_target = 5000 - len(transactions)
    if verbose:
        print(f"[*] Generating {remaining_tx_target} additional standard Indian transactions...")

    for _ in range(remaining_tx_target):
        cid = random.choice(non_dispute_customer_ids)
        prof = customer_profiles[cid]
        tx_id = f"TXN_{tx_counter:05d}"
        tx_counter += 1

        days_ago = random.randint(1, 720)
        tx_date = REFERENCE_DATE - timedelta(days=days_ago, hours=random.randint(0, 23), minutes=random.randint(0, 59))

        is_anomaly = 1 if random.random() < 0.07 else 0
        if is_anomaly:
            anomaly_type = random.choice(["EXTREME_AMOUNT", "NEW_IP_MISMATCH", "UNUSUAL_HOUR"])
            if anomaly_type == "EXTREME_AMOUNT":
                amount = round(random.uniform(45000.0, 220000.0), 2)
                anomaly_label = "Extreme ticket value anomaly"
                ip = prof["base_ip"]
                dev = prof["base_device"]
                ship = prof["base_address"]
            elif anomaly_type == "NEW_IP_MISMATCH":
                amount = round(random.uniform(3500.0, 18000.0), 2)
                anomaly_label = "Foreign proxy IP and device mismatch"
                ip = fake.ipv4_public()
                dev = f"DEV_ROGUE_{random.randint(1000, 9999)}"
                ship = _format_indian_address(fake)
            else:
                amount = round(random.uniform(6000.0, 24000.0), 2)
                anomaly_label = "High velocity off-hours burst"
                ip = prof["base_ip"]
                dev = prof["base_device"]
                ship = prof["base_address"]
        else:
            amount = round(float(np.random.gamma(shape=3.0, scale=1400.0)), 2)
            amount = max(299.0, min(amount, 22000.0))
            anomaly_label = "Normal"
            ip = prof["base_ip"]
            dev = prof["base_device"]
            ship = prof["base_address"]

        card_network = random.choices(["RuPay", "RuPay Select", "RuPay Platinum"], weights=[0.65, 0.20, 0.15])[0]
        cat = random.choice(CATEGORIES)

        transactions.append((
            tx_id, cid, MERCHANT_ID, amount, "INR", tx_date.isoformat(),
            "RuPay Card", card_network, prof["card_bin"], prof["card_last4"],
            ip, dev, prof["device_type"], ship, prof["base_address"],
            cat, "SETTLED", is_anomaly, anomaly_label
        ))

        deliv_id = f"DEL_{deliv_counter:05d}"
        deliv_counter += 1
        carrier = random.choice(CARRIERS)
        tracking = f"AWB{random.randint(10000000, 99999999)}"
        deliv_date = (tx_date + timedelta(days=random.randint(1, 4))).isoformat()
        sig = 1 if amount > 5000 else 0
        proof = f"https://proof.disputex.internal/pod/{tracking}.png" if sig else None

        deliveries.append((
            deliv_id, tx_id, carrier, tracking, "DELIVERED", deliv_date, sig, proof
        ))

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
        print("[✓] Synthetic Indian RuPay dataset generated successfully:")
        for k, v in result.items():
            print(f"    - {k}: {v}")

    return result


if __name__ == "__main__":
    generate_synthetic_dataset(DEFAULT_DB_PATH, verbose=True)
