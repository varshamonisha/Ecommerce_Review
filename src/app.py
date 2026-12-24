import streamlit as st
import pandas as pd
import plotly.express as px
import os

st.set_page_config(
    page_title="E-Commerce Review Analysis",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Intelligent E-Commerce Review Analysis")
st.write("Customer Sentiment and Product Insights Dashboard")

# Load Dataset
df = pd.read_csv("data/processed/sentiment_reviews.csv")

# Sidebar Filters
st.sidebar.header("Review Filters")

selected_category = st.sidebar.multiselect(
    "Select Category",
    options=sorted(df["category"].dropna().unique()),
    default=sorted(df["category"].dropna().unique())
)

selected_sentiment = st.sidebar.multiselect(
    "Select Sentiment",
    options=sorted(df["sentiment"].dropna().unique()),
    default=sorted(df["sentiment"].dropna().unique())
)

selected_rating = st.sidebar.multiselect(
    "Select Rating",
    options=sorted(df["rating"].dropna().unique()),
    default=sorted(df["rating"].dropna().unique())
)

# Apply Filters
df = df[
    (df["category"].isin(selected_category)) &
    (df["sentiment"].isin(selected_sentiment)) &
    (df["rating"].isin(selected_rating))
]

# Customer Review Search
st.sidebar.subheader("Search Customer Reviews")

search_text = st.sidebar.text_input(
    "Enter keyword",
    placeholder="Search reviews..."
)

if search_text:
    df = df[
        df["review_text"].fillna("").str.contains(
            search_text, case=False, regex=False
        )
        |
        df["review_title"].fillna("").str.contains(
            search_text, case=False, regex=False
        )
    ]

st.sidebar.write("Filtered Reviews:", len(df))
# Download Filtered Reviews
csv = df.to_csv(index=False).encode("utf-8")

st.sidebar.download_button(
    label="Download Reviews CSV",
    data=csv,
    file_name="filtered_reviews.csv",
    mime="text/csv"
)
# Dashboard Summary Report
summary = f"""
E-COMMERCE REVIEW ANALYSIS REPORT

Total Reviews: {len(df)}
Total Products: {df['product_name'].nunique()}
Total Brands: {df['brand'].nunique()}

Average Rating: {df['rating'].mean():.2f}

Sentiment Distribution:
{df['sentiment'].value_counts().to_string()}
"""

st.sidebar.download_button(
    label="Download Summary Report",
    data=summary,
    file_name="dashboard_summary.txt",
    mime="text/plain"
)
# Amazon Time-Based Sentiment Analysis
st.header("Amazon Reviews - Time-Based Sentiment Analysis")

st.subheader("Monthly Review Trends")

if os.path.exists("reports/monthly_review_trends.png"):
    st.image("reports/monthly_review_trends.png", width="stretch")
else:
    st.warning("Monthly review trends chart not found.")

st.subheader("Monthly Sentiment Trends")

if os.path.exists("reports/monthly_sentiment_trends.png"):
    st.image("reports/monthly_sentiment_trends.png", width="stretch")
else:
    st.warning("Monthly sentiment trends chart not found.")

# Project Overview
st.header("Project Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Reviews", len(df))
col2.metric("Products", df["product_name"].nunique())
col3.metric("Brands", df["brand"].nunique())

# Sentiment Analysis
st.header("Sentiment Analysis")

if not df.empty:
    sentiment = df["sentiment"].value_counts().reset_index()
    sentiment.columns = ["Sentiment", "Count"]

    fig = px.pie(
        sentiment,
        names="Sentiment",
        values="Count",
        title="Customer Sentiment Distribution"
    )

    st.plotly_chart(fig, width="stretch")
else:
    st.warning("No reviews match the selected filters.")

# Rating Analysis
st.header("Rating Analysis")

if not df.empty:
    fig2 = px.histogram(
        df,
        x="rating",
        title="Product Rating Distribution"
    )

    st.plotly_chart(fig2, width="stretch")

# Brand Analysis
st.header("Brand Analysis")

if not df.empty:
    brand = df.groupby("brand")["rating"].mean().reset_index()
    brand = brand.sort_values("rating", ascending=False).head(10)

    fig3 = px.bar(
        brand,
        x="brand",
        y="rating",
        title="Top 10 Brands by Average Rating"
    )

    st.plotly_chart(fig3, width="stretch")

# Category Sentiment
st.header("Category Sentiment Analysis")

if not df.empty:
    category = df.groupby(
        ["category", "sentiment"]
    ).size().reset_index(name="count")

    fig4 = px.bar(
        category,
        x="category",
        y="count",
        color="sentiment",
        barmode="group"
    )

    st.plotly_chart(fig4, width="stretch")

# Customer Review Search Results
st.header("Customer Review Search Results")

if not df.empty:
    st.dataframe(
        df[["review_title", "review_text", "rating", "sentiment"]].head(50),
        width="stretch"
    )
else:
    st.info("No matching customer reviews found.")

# Product Performance Analysis
st.header("Product Performance Analysis")

if not df.empty:
    product_performance = df.groupby("product_name").agg(
        Total_Reviews=("review_text", "count"),
        Average_Rating=("rating", "mean")
    ).reset_index()

    product_performance = product_performance.sort_values(
        "Total_Reviews", ascending=False
    ).head(10)

    st.dataframe(product_performance, width="stretch")

    fig5 = px.bar(
        product_performance,
        x="product_name",
        y="Average_Rating",
        title="Top 10 Products by Review Count",
        hover_data=["Total_Reviews"]
    )

    st.plotly_chart(fig5, width="stretch")

# Product Comparison
st.header("Product Comparison")

if os.path.exists("reports/product_comparison.csv"):
    comparison = pd.read_csv("reports/product_comparison.csv")
    st.dataframe(comparison.head(20), width="stretch")

# Aspect Analysis
st.header("Aspect Analysis")

if os.path.exists("reports/aspect_analysis.csv"):
    aspect = pd.read_csv("reports/aspect_analysis.csv")
    st.dataframe(aspect, width="stretch")

# Sentiment Forecasting
st.header("Sentiment Forecasting")

if os.path.exists("reports/sentiment_forecast.csv"):

    forecast = pd.read_csv("reports/sentiment_forecast.csv")

    st.subheader("Next 6 Months Sentiment Forecast")
    st.dataframe(forecast, width="stretch")

    for name in ["positive", "negative", "neutral", "total"]:
        st.subheader(f"{name.title()} Forecast")

        chart_path = f"reports/{name}_forecast.png"

        if os.path.exists(chart_path):
            st.image(chart_path, width="stretch")

else:
    st.warning(
        "Sentiment forecast file not found. "
        "Run sentiment forecasting first."
    )

st.success("Dashboard Loaded Successfully!")