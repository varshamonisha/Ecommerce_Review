import pandas as pd
import matplotlib.pyplot as plt
import os

# Load dataset
df = pd.read_csv("data/processed/sentiment_reviews.csv")

# Group sentiment by category
trend = df.groupby(
    ["category", "sentiment"]
).size().unstack(fill_value=0)

# Save report
os.makedirs("reports", exist_ok=True)

trend.to_csv("reports/category_sentiment_trends.csv")

# Create graph
trend.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Sentiment Analysis by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("reports/trend_analysis.png")
plt.show()

print("\nCategory Sentiment Analysis:")
print(trend)

print("\nTrend Analysis Completed!")