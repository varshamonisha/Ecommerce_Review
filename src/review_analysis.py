import pandas as pd

# Load sentiment dataset
df = pd.read_csv("data/processed/sentiment_reviews.csv")

# Separate reviews
positive = df[df["sentiment"] == "Positive"]
negative = df[df["sentiment"] == "Negative"]
neutral = df[df["sentiment"] == "Neutral"]

# Display counts
print("Positive Reviews:", len(positive))
print("Negative Reviews:", len(negative))
print("Neutral Reviews:", len(neutral))

# Save separate CSV files
positive.to_csv("data/processed/positive_reviews.csv", index=False)
negative.to_csv("data/processed/negative_reviews.csv", index=False)
neutral.to_csv("data/processed/neutral_reviews.csv", index=False)

print("Review Analysis Completed!")