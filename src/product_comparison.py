import pandas as pd
import os

# Load dataset
df = pd.read_csv("data/processed/sentiment_reviews.csv")

# Calculate product statistics
comparison = df.groupby(
    ["product_name", "brand", "category"]
).agg(
    total_reviews=("review_text", "count"),
    average_rating=("rating", "mean"),
    positive_reviews=("sentiment", lambda x: (x == "Positive").sum()),
    negative_reviews=("sentiment", lambda x: (x == "Negative").sum()),
    neutral_reviews=("sentiment", lambda x: (x == "Neutral").sum())
).reset_index()

# Calculate positive percentage
comparison["positive_percentage"] = (
    comparison["positive_reviews"] /
    comparison["total_reviews"] * 100
).round(2)

comparison["average_rating"] = comparison["average_rating"].round(2)

# Sort products by average rating
comparison = comparison.sort_values(
    by="average_rating",
    ascending=False
)

# Save report
os.makedirs("reports", exist_ok=True)

comparison.to_csv(
    "reports/product_comparison.csv",
    index=False
)

print("\nTop 10 Products:")
print(comparison.head(10).to_string(index=False))

print("\nProduct Comparison Completed!")