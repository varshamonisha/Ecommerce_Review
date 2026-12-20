import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="E-Commerce Review Analysis", layout="wide")

st.title("Intelligent E-Commerce Review Analysis")
st.subheader("Customer Sentiment and Product Insights")

df = pd.read_csv("data/processed/sentiment_reviews.csv")

col1, col2, col3 = st.columns(3)

col1.metric("Total Reviews", len(df))
col2.metric("Products", df["product_name"].nunique())
col3.metric("Brands", df["brand"].nunique())

st.header("Sentiment Analysis")

sentiment = df["sentiment"].value_counts().reset_index()
sentiment.columns = ["Sentiment", "Count"]

fig = px.pie(sentiment, names="Sentiment", values="Count")
st.plotly_chart(fig, use_container_width=True)

st.header("Rating Analysis")

fig2 = px.histogram(df, x="rating")
st.plotly_chart(fig2, use_container_width=True)

st.header("Category Analysis")

category = df.groupby(
    ["category", "sentiment"]
).size().reset_index(name="count")

fig3 = px.bar(
    category,
    x="category",
    y="count",
    color="sentiment",
    barmode="group"
)

st.plotly_chart(fig3, use_container_width=True)

st.header("Product Comparison")

comparison = pd.read_csv("reports/product_comparison.csv")
st.dataframe(comparison, use_container_width=True)

st.success("Dashboard Loaded Successfully!")