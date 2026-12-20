"""Customer segmentation with RFM features + KMeans."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

SEGMENT_NAMES = ["At Risk", "Occasional", "Loyal", "Champions"]


def rfm_table(df: pd.DataFrame) -> pd.DataFrame:
    snapshot = df["date"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("customer_id").agg(
        recency=("date", lambda s: (snapshot - s.max()).days),
        frequency=("order_id", "nunique"),
        monetary=("revenue", "sum"),
    )
    rfm["monetary"] = rfm["monetary"].round(2)
    return rfm


def segment_customers(df: pd.DataFrame, k: int = 4, seed: int = 42):
    rfm = rfm_table(df)
    scaled = StandardScaler().fit_transform(rfm[["recency", "frequency", "monetary"]])
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(scaled)
    rfm["cluster"] = km.labels_

    # name clusters by average monetary value (lowest -> "At Risk", highest -> "Champions")
    order = rfm.groupby("cluster")["monetary"].mean().sort_values().index.tolist()
    names = SEGMENT_NAMES if k == len(SEGMENT_NAMES) else [f"Segment {i+1}" for i in range(k)]
    mapping = {c: names[i] for i, c in enumerate(order)}
    rfm["segment"] = rfm["cluster"].map(mapping)

    summary = (
        rfm.groupby("segment")
        .agg(customers=("monetary", "size"),
             avg_recency_days=("recency", "mean"),
             avg_orders=("frequency", "mean"),
             avg_spend=("monetary", "mean"))
        .round(1)
        .sort_values("avg_spend")
    )
    return rfm, summary
