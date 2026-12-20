
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

parquet_file = RAW_DIR / "train-00000-of-00001.parquet"

if not parquet_file.exists():
    raise FileNotFoundError(
        f"Dataset not found: {parquet_file}"
    )

print("Reading Parquet dataset...")

df = pd.read_parquet(parquet_file)

print("Dataset loaded successfully!")
print("Total reviews:", len(df))
print("Columns:", df.columns.tolist())

# Rename original columns
df = df.rename(columns={
    "review_text": "review_text",
    "title": "review_title",
    "class_name": "category",
    "rating": "rating"
})

# Create standard project columns
df["product_name"] = df["clothing_id"].apply(
    lambda x: f"Clothing Product {x}" if pd.notna(x) else "Unknown"
)

df["brand"] = "Unknown"
df["review_date"] = None
df["source"] = "Kaggle Women's Clothing E-Commerce Reviews"

# Select useful columns
df = df[
    [
        "review_text",
        "review_title",
        "product_name",
        "brand",
        "category",
        "rating",
        "review_date",
        "source"
    ]
]

output_file = PROCESSED_DIR / "clothing_reviews.csv"

df.to_csv(output_file, index=False)

print("CSV conversion completed!")
print("Saved to:", output_file)
print("Total rows:", len(df))
