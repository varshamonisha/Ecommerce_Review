import pandas as pd
import matplotlib.pyplot as plt
import os

# Load Amazon dataset
df = pd.read_csv("data/processed/amazon_reviews_cleaned.csv")

# Convert review dates
df["review_date"] = pd.to_datetime(
    df["review_date"], errors="coerce"
)

# Remove missing dates
df = df.dropna(subset=["review_date"])

# Extract month
df["month"] = df["review_date"].dt.to_period("M")

# Monthly review count
monthly_reviews = df.groupby("month").size()

# Monthly sentiment count
monthly_sentiment = pd.crosstab(
    df["month"], df["sentiment"]
)

# Create reports directory
os.makedirs("reports", exist_ok=True)

# Save monthly data
monthly_reviews.to_csv(
    "reports/monthly_review_trends.csv"
)

monthly_sentiment.to_csv(
    "reports/monthly_sentiment_trends.csv"
)

# Chart 1: Monthly review trends
plt.figure(figsize=(14, 6))

monthly_reviews.plot()

plt.title("Monthly Amazon Review Trends")
plt.xlabel("Month")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("reports/monthly_review_trends.png")
plt.close()

# Chart 2: Monthly sentiment trends
plt.figure(figsize=(14, 6))

monthly_sentiment.plot()

plt.title("Monthly Sentiment Trends")
plt.xlabel("Month")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("reports/monthly_sentiment_trends.png")
plt.close()

print("Time-Based Sentiment Analysis Completed!")
print("Total Reviews:", len(df))
print("\nMonthly Review Trends:")
print(monthly_reviews.tail(10))

print("\nMonthly Sentiment Trends:")
print(monthly_sentiment.tail(10))

print("\nCharts saved successfully in reports folder!")