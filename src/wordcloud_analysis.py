import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS
import os

# Load dataset
df = pd.read_csv("data/processed/sentiment_reviews.csv")

# Remove empty reviews
df = df.dropna(subset=["review_text"])

# Combine reviews
text = " ".join(df["review_text"].astype(str))

# Generate word cloud
wordcloud = WordCloud(
    width=1200,
    height=600,
    background_color="white",
    stopwords=STOPWORDS,
    max_words=100
).generate(text)

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Display word cloud
plt.figure(figsize=(12, 6))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Customer Review Word Cloud")

# Save image
plt.savefig("reports/wordcloud.png")
plt.show()

print("Word Cloud Analysis Completed!")
