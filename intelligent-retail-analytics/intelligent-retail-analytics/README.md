# Intelligent Retail Analytics (Simple Base Version)

A small, beginner-friendly Python project that turns retail sales data into insights using analytics and machine learning.

## Features

| Module | What it does | Technique |
|---|---|---|
| `src/analytics.py` | KPIs, monthly trend, top products, revenue by category/store | pandas |
| `src/forecasting.py` | Predicts daily revenue for the next N days | Random Forest on lag features |
| `src/segmentation.py` | Groups customers into Champions / Loyal / Occasional / At Risk | RFM + KMeans |
| `src/recommendation.py` | "Customers who buy X also buy Y" | Market-basket (support, confidence, lift) |
| `app.py` | Interactive dashboard | Streamlit |

## Project structure

```
intelligent-retail-analytics/
├── main.py              # runs the whole pipeline, writes reports to outputs/
├── app.py               # Streamlit dashboard
├── requirements.txt
├── data/                # retail_sales.csv is auto-generated on first run
├── outputs/             # CSV reports and PNG charts
└── src/
    ├── data_generator.py
    ├── analytics.py
    ├── forecasting.py
    ├── segmentation.py
    └── recommendation.py
```

## Setup and run

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python main.py                  # run the pipeline
streamlit run app.py            # open the dashboard
```

## Using your own data

Put a CSV at `data/retail_sales.csv` with these columns and it will be used instead of the synthetic data:

`order_id, date, customer_id, store, product, category, price, quantity, revenue`

## Output files

- `outputs/top_products.csv`
- `outputs/forecast_next_14_days.csv`
- `outputs/customer_segments.csv`
- `outputs/association_rules.csv`
- `outputs/sales_overview.png`, `forecast.png`, `segments.png`

## Ideas for extension

- Forecast per product or per store
- Add price elasticity / dynamic pricing
- Add churn prediction for the "At Risk" segment
- Connect to a real database or POS export
