import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import os

# Load combined dataset
df = pd.read_csv("data/processed/combined_reviews.csv")

# Remove empty reviews
df = df.dropna(subset=["review_text"])
df["review_text"] = df["review_text"].astype(str)

# Load pretrained embedding model
print("Loading embedding model...")

model = SentenceTransformer("all-MiniLM-L6-v2")

# Generate semantic embeddings
print("Generating review embeddings...")

embeddings = model.encode(
    df["review_text"].tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# Create output folder
os.makedirs("data/processed", exist_ok=True)

# Save embeddings
np.save(
    "data/processed/review_embeddings.npy",
    embeddings
)

# Save review information
df.to_csv(
    "data/processed/embedding_metadata.csv",
    index=False
)

print("\nSEMANTIC EMBEDDING ANALYSIS COMPLETED!")
print("Total reviews:", len(embeddings))
print("Embedding shape:", embeddings.shape)
print("Embedding dimension:", embeddings.shape[1])