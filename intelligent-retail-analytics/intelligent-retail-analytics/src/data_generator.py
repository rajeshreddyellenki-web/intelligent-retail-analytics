"""Generate a synthetic retail transactions dataset.

Replace this with your own CSV (same columns) to use real data:
order_id, date, customer_id, store, product, category, price, quantity, revenue
"""
from pathlib import Path

import numpy as np
import pandas as pd

PRODUCTS = [
    # (product, category, base_price)
    ("Milk 1L", "Grocery", 1.2),
    ("Bread", "Grocery", 1.5),
    ("Eggs (12)", "Grocery", 2.8),
    ("Rice 5kg", "Grocery", 9.5),
    ("Apple Juice", "Beverages", 2.2),
    ("Cola 2L", "Beverages", 1.9),
    ("Coffee 250g", "Beverages", 6.5),
    ("Shampoo", "Personal Care", 5.4),
    ("Toothpaste", "Personal Care", 2.7),
    ("Soap (4 pack)", "Personal Care", 3.9),
    ("Detergent", "Household", 8.8),
    ("Dish Soap", "Household", 2.9),
    ("Notebook", "Stationery", 1.8),
    ("Pen Set", "Stationery", 3.2),
    ("USB Cable", "Electronics", 7.5),
    ("Earphones", "Electronics", 14.0),
]
STORES = ["Downtown", "Mall", "Suburb", "Airport"]

# Products that tend to be bought together (gives the recommender something to learn)
BUNDLES = [
    ("Milk 1L", "Bread"),
    ("Bread", "Eggs (12)"),
    ("Coffee 250g", "Milk 1L"),
    ("Shampoo", "Soap (4 pack)"),
    ("Notebook", "Pen Set"),
    ("USB Cable", "Earphones"),
]


def generate_data(n_customers: int = 400, days: int = 365, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2025-01-01")
    prod_df = pd.DataFrame(PRODUCTS, columns=["product", "category", "base_price"])
    # each customer has a "loyalty" level -> how often they shop
    loyalty = rng.gamma(shape=2.0, scale=1.0, size=n_customers)
    loyalty = loyalty / loyalty.sum()

    rows = []
    order_id = 1
    for d in range(days):
        date = start + pd.Timedelta(days=d)
        weekend = 1.35 if date.dayofweek >= 5 else 1.0
        season = 1.0 + 0.25 * np.sin(2 * np.pi * (date.dayofyear - 80) / 365)
        holiday = 1.5 if date.month == 12 and date.day >= 15 else 1.0
        trend = 1.0 + 0.0006 * d
        n_orders = rng.poisson(45 * weekend * season * holiday * trend)

        customers = rng.choice(n_customers, size=n_orders, p=loyalty)
        for cust in customers:
            n_items = rng.integers(1, 5)
            items = set(rng.choice(len(prod_df), size=n_items, replace=False))
            # sometimes add a bundle partner
            if rng.random() < 0.45:
                a, b = BUNDLES[rng.integers(0, len(BUNDLES))]
                items.update(prod_df.index[prod_df["product"].isin([a, b])].tolist())
            store = STORES[rng.integers(0, len(STORES))]
            for idx in items:
                p = prod_df.loc[idx]
                price = round(p.base_price * rng.uniform(0.95, 1.08), 2)
                qty = int(rng.integers(1, 4))
                rows.append(
                    (order_id, date, f"C{cust:04d}", store, p["product"],
                     p["category"], price, qty, round(price * qty, 2))
                )
            order_id += 1

    return pd.DataFrame(
        rows,
        columns=["order_id", "date", "customer_id", "store", "product",
                 "category", "price", "quantity", "revenue"],
    )


def load_or_generate(path: str = "data/retail_sales.csv") -> pd.DataFrame:
    p = Path(path)
    if p.exists():
        return pd.read_csv(p, parse_dates=["date"])
    p.parent.mkdir(parents=True, exist_ok=True)
    df = generate_data()
    df.to_csv(p, index=False)
    return df


if __name__ == "__main__":
    data = load_or_generate()
    print(data.head())
    print(f"{len(data):,} rows saved to data/retail_sales.csv")
