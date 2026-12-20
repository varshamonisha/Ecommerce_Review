import pandas as pd
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

# Load dataset
df = pd.read_csv("data/processed/sentiment_reviews.csv")

# Remove empty reviews
df = df.dropna(subset=["review_text"])

# Convert reviews into numerical values
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X = vectorizer.fit_transform(df["review_text"].astype(str))

# Apply K-Means clustering
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

df["cluster"] = kmeans.fit_predict(X)

# Display cluster counts
print("Review Clustering Results:")
print(df["cluster"].value_counts().sort_index())

# Save clustered reviews
os.makedirs("data/processed", exist_ok=True)
df.to_csv("data/processed/clustered_reviews.csv", index=False)

# Save top keywords for each cluster
terms = vectorizer.get_feature_names_out()

print("\nTop Keywords in Each Cluster:")

for i, center in enumerate(kmeans.cluster_centers_):
    top_indices = center.argsort()[-10:][::-1]
    keywords = [terms[index] for index in top_indices]

    print(f"Cluster {i}: {', '.join(keywords)}")

# Save model
os.makedirs("models", exist_ok=True)

import joblib
joblib.dump(kmeans, "models/kmeans_model.pkl")
joblib.dump(vectorizer, "models/clustering_vectorizer.pkl")

print("\nReview Clustering Completed!")