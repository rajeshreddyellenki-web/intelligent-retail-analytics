"""Run the full Intelligent Retail Analytics pipeline.

    python main.py

Outputs (CSV reports + PNG charts) are written to the `outputs/` folder.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt

from src.analytics import daily_revenue, kpis, monthly_revenue, revenue_by, top_products
from src.data_generator import load_or_generate
from src.forecasting import train_and_forecast
from src.recommendation import association_rules
from src.segmentation import segment_customers

OUT = Path("outputs")
OUT.mkdir(exist_ok=True)


def main():
    print("=== Intelligent Retail Analytics ===\n")
    df = load_or_generate("data/retail_sales.csv")
    print(f"Loaded {len(df):,} line items.\n")

    # 1. KPIs
    print("[1] Key metrics")
    for k, v in kpis(df).items():
        print(f"    {k:>18}: {v:,}")
    top = top_products(df)
    top.to_csv(OUT / "top_products.csv", index=False)
    print("\n    Top 5 products by revenue:")
    print(top.head(5).to_string(index=False))

    # charts: monthly revenue + revenue by category/store
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    monthly_revenue(df).plot(ax=ax[0], marker="o", title="Monthly revenue")
    revenue_by(df, "category").plot.bar(ax=ax[1], title="Revenue by category")
    revenue_by(df, "store").plot.bar(ax=ax[2], title="Revenue by store")
    plt.tight_layout()
    fig.savefig(OUT / "sales_overview.png", dpi=120)
    plt.close(fig)

    # 2. Forecasting
    print("\n[2] Revenue forecasting (Random Forest)")
    daily = daily_revenue(df)
    metrics, test_frame, forecast = train_and_forecast(daily, horizon=14)
    print(f"    Hold-out error (last 30 days): {metrics}")
    forecast.round(2).to_csv(OUT / "forecast_next_14_days.csv", header=True)
    print("    Next 14 days forecast saved to outputs/forecast_next_14_days.csv")

    fig, ax = plt.subplots(figsize=(10, 4))
    daily.iloc[-60:].plot(ax=ax, label="actual")
    test_frame["predicted"].plot(ax=ax, label="test prediction", linestyle="--")
    forecast.plot(ax=ax, label="forecast", linestyle="--", marker="o", markersize=3)
    ax.set_title("Daily revenue: actual vs forecast")
    ax.legend()
    plt.tight_layout()
    fig.savefig(OUT / "forecast.png", dpi=120)
    plt.close(fig)

    # 3. Customer segmentation
    print("\n[3] Customer segmentation (RFM + KMeans)")
    rfm, summary = segment_customers(df)
    rfm.to_csv(OUT / "customer_segments.csv")
    print(summary.to_string())

    fig, ax = plt.subplots(figsize=(6, 4))
    for seg, g in rfm.groupby("segment"):
        ax.scatter(g["frequency"], g["monetary"], label=seg, alpha=0.7)
    ax.set_xlabel("Orders (frequency)")
    ax.set_ylabel("Total spend (monetary)")
    ax.set_title("Customer segments")
    ax.legend()
    plt.tight_layout()
    fig.savefig(OUT / "segments.png", dpi=120)
    plt.close(fig)

    # 4. Product recommendations
    print("\n[4] Products frequently bought together (top 8 rules by lift)")
    rules = association_rules(df)
    rules.to_csv(OUT / "association_rules.csv", index=False)
    print(rules.head(8).to_string(index=False))

    print("\nDone. Reports and charts are in the 'outputs/' folder.")
    print("Launch the dashboard with:  streamlit run app.py")


if __name__ == "__main__":
    main()
