"""Market-basket analysis: which products are bought together (support / confidence / lift)."""
from itertools import combinations
from collections import Counter

import pandas as pd


def association_rules(df: pd.DataFrame, min_support: float = 0.02, min_lift: float = 1.0) -> pd.DataFrame:
    baskets = df.groupby("order_id")["product"].apply(lambda s: sorted(set(s)))
    n = len(baskets)

    item_counts = Counter(p for b in baskets for p in b)
    pair_counts = Counter(pair for b in baskets for pair in combinations(b, 2))

    rows = []
    for (a, b), c in pair_counts.items():
        support = c / n
        if support < min_support:
            continue
        for ant, con in ((a, b), (b, a)):
            confidence = c / item_counts[ant]
            lift = confidence / (item_counts[con] / n)
            if lift >= min_lift:
                rows.append((ant, con, round(support, 4), round(confidence, 3), round(lift, 2)))

    rules = pd.DataFrame(rows, columns=["if_buys", "also_buys", "support", "confidence", "lift"])
    return rules.sort_values("lift", ascending=False).reset_index(drop=True)


def recommend(rules: pd.DataFrame, product: str, top_n: int = 3) -> pd.DataFrame:
    return rules[rules["if_buys"] == product].head(top_n)[["also_buys", "confidence", "lift"]]
