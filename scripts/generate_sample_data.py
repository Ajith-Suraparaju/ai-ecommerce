"""Generate a realistic synthetic dataset with the exact same schema as the real data.

Useful for CI, demos, and for anyone cloning the repo without the private data.

    python scripts/generate_sample_data.py --out data/raw --orders 6000
"""
from __future__ import annotations

import argparse
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

STATES = {  # state: (lat, lng, weight, main city)
    "SP": (-23.55, -46.63, 0.42, "sao paulo"), "RJ": (-22.91, -43.17, 0.13, "rio de janeiro"),
    "MG": (-19.92, -43.94, 0.12, "belo horizonte"), "RS": (-30.03, -51.23, 0.06, "porto alegre"),
    "PR": (-25.43, -49.27, 0.05, "curitiba"), "SC": (-27.59, -48.55, 0.04, "florianopolis"),
    "BA": (-12.97, -38.50, 0.04, "salvador"), "DF": (-15.79, -47.88, 0.03, "brasilia"),
    "GO": (-16.68, -49.25, 0.03, "goiania"), "PE": (-8.05, -34.88, 0.02, "recife"),
    "CE": (-3.73, -38.52, 0.02, "fortaleza"), "AM": (-3.12, -60.02, 0.02, "manaus"),
    "PA": (-1.46, -48.49, 0.02, "belem"),
}
CATEGORIES = {  # category: (price mean, weight g mean, brands)
    "electronics": (450, 900, ["Voltix", "Nexon", "Lumina"]),
    "computers_accessories": (220, 600, ["ByteWorks", "Keyly", "Nexon"]),
    "health_beauty": (80, 350, ["Bella", "PureSkin", "Vita"]),
    "bed_bath_table": (120, 1800, ["Casa Bela", "Softly", "Linho"]),
    "sports_leisure": (150, 1200, ["Atleta", "Movi", "Peak"]),
    "furniture_decor": (300, 6000, ["Madeira", "Casa Bela", "Forma"]),
    "housewares": (70, 900, ["Lar", "Cozi", "Prático"]),
    "watches_gifts": (250, 300, ["Tempo", "Lumina", "Gala"]),
    "toys": (90, 700, ["Brinca", "Kidz", "Pula"]),
    "garden_tools": (130, 2500, ["Verde", "Raiz", "Forte"]),
}
ADJ = ["Pro", "Max", "Lite", "Classic", "Smart", "Eco", "Plus", "Mini", "Ultra", "Prime"]
FIRST_M = ["Lucas", "Gabriel", "Rafael", "Pedro", "Mateus", "João", "Bruno", "Thiago", "Diego", "Felipe"]
FIRST_F = ["Ana", "Julia", "Mariana", "Beatriz", "Camila", "Larissa", "Fernanda", "Leticia", "Amanda", "Bruna"]
LAST = ["Silva", "Santos", "Oliveira", "Souza", "Lima", "Pereira", "Costa", "Rodrigues", "Almeida", "Ferreira"]
SEGMENTS = ["Consumer", "Corporate", "Home Office", "VIP"]

POS = [("Great product", "Arrived before the deadline, very well packaged. Highly recommend this seller."),
       ("Excellent", "Exactly as described, good quality for the price. Would buy again."),
       ("Very satisfied", "Fast delivery and the product works perfectly."),
       ("Recommend", "Good value for money, the seller answered all my questions quickly.")]
MID = [("OK", "Product is fine but the packaging was a bit damaged."),
       ("Average", "Does the job, quality could be better for this price."),
       ("Reasonable", "Delivery took longer than I expected but the product is okay.")]
NEG = [("Late delivery", "The order arrived very late, well after the estimated date. Disappointed."),
       ("Never arrived", "I still have not received my product and the seller does not reply."),
       ("Poor quality", "The product broke after a few days, very poor quality, want a refund."),
       ("Wrong item", "I received a different product from the one I ordered. Requesting exchange."),
       ("Damaged", "Box arrived crushed and the item was damaged. Freight was too expensive too.")]


def uid() -> str:
    return uuid.uuid4().hex


def main(out: Path, n_orders: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    st_codes = list(STATES)
    st_w = np.array([STATES[s][2] for s in st_codes])
    st_w /= st_w.sum()

    # --- geolocation: 40 zip prefixes per state
    geo_rows = []
    for i, s in enumerate(st_codes):
        lat, lng, _, city = STATES[s]
        for j in range(40):
            geo_rows.append((10000 + i * 1000 + j, lat + rng.normal(0, 0.6), lng + rng.normal(0, 0.6), city, s))
    geo = pd.DataFrame(geo_rows, columns=["zip_code_prefix", "geolocation_lat", "geolocation_lng",
                                          "geolocation_city", "geolocation_state"])
    zips_by_state = geo.groupby("geolocation_state").zip_code_prefix.apply(list).to_dict()

    def person(n):
        gender = rng.choice(["M", "F"], n)
        names = [f"{rng.choice(FIRST_M if g == 'M' else FIRST_F)} {rng.choice(LAST)}" for g in gender]
        return gender, names

    # --- customers
    n_cust = int(n_orders * 0.85)
    states = rng.choice(st_codes, n_cust, p=st_w)
    g, names = person(n_cust)
    unique_ids = [uid() for _ in range(int(n_cust * 0.93))]
    customers = pd.DataFrame({
        "customer_id": [uid() for _ in range(n_cust)],
        "customer_unique_id": rng.choice(unique_ids, n_cust),
        "customer_name": names, "customer_gender": g,
        "customer_age": rng.integers(18, 75, n_cust),
        "customer_zip_code_prefix": [rng.choice(zips_by_state[s]) for s in states],
        "customer_city": [STATES[s][3] for s in states], "customer_state": states,
        "customer_segment": rng.choice(SEGMENTS, n_cust, p=[0.6, 0.2, 0.15, 0.05]),
    })

    # --- sellers (concentrated in SP)
    n_sel = max(30, n_orders // 40)
    s_states = rng.choice(st_codes, n_sel, p=np.r_[0.6, np.full(len(st_codes) - 1, 0.4 / (len(st_codes) - 1))])
    g, names = person(n_sel)
    sellers = pd.DataFrame({
        "seller_id": [uid() for _ in range(n_sel)],
        "seller_company_name": [f"{rng.choice(LAST)} {rng.choice(['Comercio', 'Store', 'Shop', 'Distribuidora'])} Ltda" for _ in range(n_sel)],
        "seller_contact_name": names, "seller_contact_gender": g,
        "seller_contact_age": rng.integers(22, 65, n_sel),
        "seller_zip_code_prefix": [rng.choice(zips_by_state[s]) for s in s_states],
        "seller_city": [STATES[s][3] for s in s_states], "seller_state": s_states,
    })
    seller_quality = dict(zip(sellers.seller_id, rng.beta(8, 2, n_sel)))  # hidden quality

    # --- products
    n_prod = max(100, n_orders // 8)
    cats = rng.choice(list(CATEGORIES), n_prod)
    rows = []
    for c in cats:
        pm, wm, brands = CATEGORIES[c]
        price = round(float(rng.lognormal(np.log(pm), 0.45)), 2)
        brand = rng.choice(brands)
        rows.append((uid(), c, f"{brand} {c.split('_')[0].title()} {rng.choice(ADJ)} {rng.integers(100, 999)}", brand,
                     int(max(50, rng.normal(wm, wm * 0.4))), int(rng.integers(10, 80)), int(rng.integers(2, 50)),
                     int(rng.integers(8, 60)), round(price * rng.uniform(0.45, 0.75), 2), price))
    products = pd.DataFrame(rows, columns=["product_id", "product_category_name", "product_name", "product_brand",
                                           "product_weight_g", "product_length_cm", "product_height_cm",
                                           "product_width_cm", "cost", "price"])

    # --- orders, items, payments, reviews
    geo_idx = geo.set_index("zip_code_prefix")
    cust = customers.sample(n_orders, replace=True, random_state=seed).reset_index(drop=True)
    start = pd.Timestamp("2023-01-01")
    order_rows, item_rows, pay_rows, rev_rows = [], [], [], []
    for _, c in cust.iterrows():
        oid = uid()
        purchase = start + pd.Timedelta(days=float(rng.uniform(0, 700))) + pd.Timedelta(hours=float(rng.uniform(0, 24)))
        status = rng.choice(["delivered", "shipped", "canceled", "processing"], p=[0.93, 0.03, 0.02, 0.02])
        n_items = int(rng.choice([1, 1, 1, 1, 2, 2, 3]))
        seller = sellers.iloc[rng.integers(n_sel)]
        prods = products.sample(n_items, random_state=int(rng.integers(1e9)))
        cg = geo_idx.loc[c.customer_zip_code_prefix]
        sg = geo_idx.loc[seller.seller_zip_code_prefix]
        dist = float(np.hypot(cg.geolocation_lat - sg.geolocation_lat, cg.geolocation_lng - sg.geolocation_lng) * 111)
        weight = prods.product_weight_g.sum() / 1000
        approved = purchase + pd.Timedelta(hours=float(rng.uniform(0.2, 30)))
        est_days = int(10 + dist / 120 + rng.integers(0, 8))
        true_days = max(1.0, rng.gamma(4, 1.2) + dist / 180 + weight * 0.25 + (1 - seller_quality[seller.seller_id]) * 12
                        + (3 if purchase.month in (11, 12) else 0))
        delivered = purchase + pd.Timedelta(days=true_days) if status == "delivered" else pd.NaT
        carrier = approved + pd.Timedelta(days=float(rng.uniform(0.5, 3))) if status in ("delivered", "shipped") else pd.NaT
        estimated = (purchase + pd.Timedelta(days=est_days)).normalize()
        order_rows.append((oid, c.customer_id, status, purchase, approved, carrier, delivered, estimated))

        total = 0.0
        for k, (_, p) in enumerate(prods.iterrows(), start=1):
            disc = float(rng.choice([0, 0, 0, 0.05, 0.1, 0.15, 0.2]))
            freight = round(5 + p.product_weight_g / 1000 * 2.2 + dist / 300 + rng.uniform(0, 6), 2)
            item_rows.append((oid, k, p.product_id, seller.seller_id, approved + pd.Timedelta(days=3),
                              p.price, freight, disc))
            total += p.price * (1 - disc) + freight
        ptype = rng.choice(["credit_card", "boleto", "voucher", "debit_card"], p=[0.74, 0.19, 0.04, 0.03])
        inst = int(rng.integers(1, 11)) if ptype == "credit_card" else 1
        if ptype == "voucher" and total > 30:
            pay_rows += [(oid, 1, "voucher", 1, 30.0), (oid, 2, "credit_card", inst, round(total - 30, 2))]
        else:
            pay_rows.append((oid, 1, ptype, inst, round(total, 2)))

        if status in ("delivered", "canceled") and rng.random() < 0.95:
            late = status == "delivered" and delivered > estimated
            lateness = (delivered - estimated).days if late else 0
            logit = -0.2 + 2.5 * seller_quality[seller.seller_id] - 0.45 * lateness - (3.0 if status == "canceled" else 0) - 1.5 * late
            score = int(np.clip(np.round(1 + 4 / (1 + np.exp(-logit + rng.normal(0, 1.5)))), 1, 5))
            pool = POS if score >= 4 else MID if score == 3 else NEG
            title, msg = pool[rng.integers(len(pool))]
            has_text = rng.random() < (0.35 if score >= 4 else 0.8)
            created = (delivered if pd.notna(delivered) else purchase + pd.Timedelta(days=20)).normalize() + pd.Timedelta(days=1)
            rev_rows.append((uid(), oid, score, title if has_text else None, msg if has_text else None,
                             created, created + pd.Timedelta(hours=float(rng.uniform(2, 72)))))

    orders = pd.DataFrame(order_rows, columns=["order_id", "customer_id", "order_status", "order_purchase_timestamp",
                                               "order_approved_at", "order_delivered_carrier_date",
                                               "order_delivered_customer_date", "order_estimated_delivery_date"])
    items = pd.DataFrame(item_rows, columns=["order_id", "order_item_id", "product_id", "seller_id",
                                             "shipping_limit_date", "price", "freight_value", "discount_rate"])
    pays = pd.DataFrame(pay_rows, columns=["order_id", "payment_sequential", "payment_type",
                                           "payment_installments", "payment_value"])
    revs = pd.DataFrame(rev_rows, columns=["review_id", "order_id", "review_score", "review_comment_title",
                                           "review_comment_message", "review_creation_date", "review_answer_timestamp"])

    for name, df in {"customers": customers, "geolocation": geo, "order_items": items, "order_payment": pays,
                     "order_reviews": revs, "orders": orders, "products": products, "sellers": sellers}.items():
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"wrote {name:14s} {len(df):7d} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    ap.add_argument("--orders", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.out, a.orders, a.seed)
