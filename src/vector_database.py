import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
import joblib
import os

# Load embeddings and review data
embeddings = np.load("data/processed/review_embeddings.npy")
df = pd.read_csv("data/processed/embedding_metadata.csv")

# Create similarity search model
model = NearestNeighbors(
    n_neighbors=5,
    metric="cosine"
)

model.fit(embeddings)

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/vector_search_model.pkl")

# Search similar reviews
print("Vector Search System Ready!")

review_number = int(input("Enter review number (0 to 22639): "))

distances, indexes = model.kneighbors(
    embeddings[review_number].reshape(1, -1)
)

print("\nSimilar Reviews:\n")

for index, distance in zip(indexes[0], distances[0]):
    print("Review:", df.iloc[index]["review_text"])
    print("Similarity:", round(1 - distance, 3))
    print("--------------------------")

print("Vector Search Completed!")