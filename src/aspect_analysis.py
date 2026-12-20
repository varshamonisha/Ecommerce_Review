import pandas as pd
import os
from textblob import TextBlob

# Load dataset
df = pd.read_csv("data/processed/sentiment_reviews.csv")

# Product aspects and related keywords
aspects = {
    "Camera": ["camera", "photo", "picture", "image"],
    "Battery": ["battery", "charging", "backup"],
    "Display": ["display", "screen"],
    "Performance": ["performance", "speed", "processor"],
    "Design": ["design", "look", "build quality"],
    "Sound": ["sound", "speaker", "audio"],
    "Price": ["price", "cost", "expensive", "value"]
}

results = []

# Analyse each review
for _, row in df.iterrows():

    review = str(row["review_text"]).lower()

    # Check each aspect
    for aspect, keywords in aspects.items():

        if any(keyword in review for keyword in keywords):

            polarity = TextBlob(review).sentiment.polarity

            if polarity > 0.1:
                sentiment = "Positive"
            elif polarity < -0.1:
                sentiment = "Negative"
            else:
                sentiment = "Neutral"

            results.append({
                "product_name": row["product_name"],
                "aspect": aspect,
                "sentiment": sentiment,
                "review_text": review
            })

# Convert results into DataFrame
aspect_df = pd.DataFrame(results)

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Save detailed results
aspect_df.to_csv("reports/aspect_analysis.csv", index=False)

# Display aspect sentiment counts
if not aspect_df.empty:

    summary = pd.crosstab(
        aspect_df["aspect"],
        aspect_df["sentiment"]
    )

    print("ASPECT-BASED SENTIMENT ANALYSIS")
    print(summary)

    summary.to_csv("reports/aspect_sentiment_summary.csv")

else:
    print("No product aspects found.")

print("\nAspect Analysis Completed!")