import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt
import os

# Load dataset
df = pd.read_csv("data/processed/cleaned_reviews.csv")

# Remove empty reviews
df = df.dropna(subset=["review_text"])

# Calculate sentiment
def analyze_sentiment(text):
    polarity = TextBlob(str(text)).sentiment.polarity

    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# Apply sentiment analysis
df["sentiment"] = df["review_text"].apply(analyze_sentiment)

# Display results
print("\nSentiment Analysis Results:")
print(df["sentiment"].value_counts())

# Save results
df.to_csv("data/processed/sentiment_reviews.csv", index=False)

# Count sentiments
sentiment_counts = df["sentiment"].value_counts()

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Bar Chart
plt.figure(figsize=(8, 5))
sentiment_counts.plot(kind="bar")
plt.title("Customer Review Sentiment Analysis")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig("reports/sentiment_bar_chart.png")
plt.show()

# Pie Chart
plt.figure(figsize=(7, 7))
sentiment_counts.plot(kind="pie", autopct="%1.1f%%")
plt.title("Customer Review Sentiment Distribution")
plt.ylabel("")
plt.tight_layout()
plt.savefig("reports/sentiment_pie_chart.png")
plt.show()

print("\nSentiment Analysis and Visualization Completed!")