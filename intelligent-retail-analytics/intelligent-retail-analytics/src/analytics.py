"""Descriptive sales analytics (KPIs, trends, top products)."""
import pandas as pd


def kpis(df: pd.DataFrame) -> dict:
    return {
        "total_revenue": round(df["revenue"].sum(), 2),
        "total_orders": int(df["order_id"].nunique()),
        "unique_customers": int(df["customer_id"].nunique()),
        "avg_order_value": round(df.groupby("order_id")["revenue"].sum().mean(), 2),
        "items_per_order": round(df.groupby("order_id")["quantity"].sum().mean(), 2),
    }


def monthly_revenue(df: pd.DataFrame) -> pd.Series:
    return df.set_index("date")["revenue"].resample("MS").sum()


def daily_revenue(df: pd.DataFrame) -> pd.Series:
    return df.set_index("date")["revenue"].resample("D").sum()


def revenue_by(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby(col)["revenue"].sum().sort_values(ascending=False)


def top_products(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    out = (
        df.groupby(["product", "category"])
        .agg(units=("quantity", "sum"), revenue=("revenue", "sum"))
        .sort_values("revenue", ascending=False)
        .head(n)
        .reset_index()
    )
    out["revenue"] = out["revenue"].round(2)
    return out
