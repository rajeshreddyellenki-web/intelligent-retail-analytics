"""Streamlit dashboard:  streamlit run app.py"""
import streamlit as st

from src.analytics import daily_revenue, kpis, monthly_revenue, revenue_by, top_products
from src.data_generator import load_or_generate
from src.forecasting import train_and_forecast
from src.recommendation import association_rules, recommend
from src.segmentation import segment_customers

st.set_page_config(page_title="Intelligent Retail Analytics", layout="wide")
st.title("Intelligent Retail Analytics")


@st.cache_data
def get_data():
    return load_or_generate("data/retail_sales.csv")


df = get_data()

# sidebar filters
stores = st.sidebar.multiselect("Store", sorted(df["store"].unique()), default=sorted(df["store"].unique()))
cats = st.sidebar.multiselect("Category", sorted(df["category"].unique()), default=sorted(df["category"].unique()))
view = df[df["store"].isin(stores) & df["category"].isin(cats)]

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Forecast", "Customers", "Recommendations"])

with tab1:
    k = kpis(view)
    c = st.columns(5)
    c[0].metric("Revenue", f"{k['total_revenue']:,.0f}")
    c[1].metric("Orders", f"{k['total_orders']:,}")
    c[2].metric("Customers", f"{k['unique_customers']:,}")
    c[3].metric("Avg order value", f"{k['avg_order_value']:.2f}")
    c[4].metric("Items / order", f"{k['items_per_order']:.2f}")
    st.subheader("Monthly revenue")
    st.line_chart(monthly_revenue(view))
    left, right = st.columns(2)
    left.subheader("Revenue by category")
    left.bar_chart(revenue_by(view, "category"))
    right.subheader("Top products")
    right.dataframe(top_products(view), hide_index=True)

with tab2:
    horizon = st.slider("Forecast horizon (days)", 7, 60, 14)
    metrics, test_frame, forecast = train_and_forecast(daily_revenue(view), horizon=horizon)
    st.write("Hold-out error (last 30 days):", metrics)
    st.line_chart(test_frame)
    st.subheader("Forecast")
    st.line_chart(forecast)

with tab3:
    rfm, summary = segment_customers(view)
    st.subheader("Segment summary")
    st.dataframe(summary)
    st.subheader("Customers")
    st.dataframe(rfm.sort_values("monetary", ascending=False))

with tab4:
    rules = association_rules(view)
    product = st.selectbox("Pick a product", sorted(view["product"].unique()))
    st.write(f"Customers who buy **{product}** also tend to buy:")
    st.dataframe(recommend(rules, product), hide_index=True)
    with st.expander("All association rules"):
        st.dataframe(rules, hide_index=True)
