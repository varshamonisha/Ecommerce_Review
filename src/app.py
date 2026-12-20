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

# Load dataset
df = pd.read_csv("data/processed/sentiment_reviews.csv")

# Summary
st.header("Project Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Reviews", len(df))
col2.metric("Products", df["product_name"].nunique())
col3.metric("Brands", df["brand"].nunique())

# Sentiment analysis
st.header("Sentiment Analysis")

sentiment = df["sentiment"].value_counts().reset_index()
sentiment.columns = ["Sentiment", "Count"]

fig = px.pie(
    sentiment,
    names="Sentiment",
    values="Count",
    title="Customer Sentiment Distribution"
)

st.plotly_chart(fig, width="stretch")

# Rating analysis
st.header("Rating Analysis")

fig2 = px.histogram(
    df,
    x="rating",
    title="Product Rating Distribution"
)

st.plotly_chart(fig2, width="stretch")

# Brand analysis
st.header("Brand Analysis")

brand = df.groupby("brand")["rating"].mean().reset_index()
brand = brand.sort_values("rating", ascending=False).head(10)

fig3 = px.bar(
    brand,
    x="brand",
    y="rating",
    title="Top 10 Brands by Average Rating"
)

st.plotly_chart(fig3, width="stretch")

# Category sentiment
st.header("Category Sentiment Analysis")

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

# Product comparison
st.header("Product Comparison")

if os.path.exists("reports/product_comparison.csv"):
    comparison = pd.read_csv("reports/product_comparison.csv")
    st.dataframe(comparison.head(20), width="stretch")

# Aspect analysis
st.header("Aspect Analysis")

if os.path.exists("reports/aspect_analysis.csv"):
    aspect = pd.read_csv("reports/aspect_analysis.csv")
    st.dataframe(aspect, width="stretch")

st.success("Dashboard Loaded Successfully!")