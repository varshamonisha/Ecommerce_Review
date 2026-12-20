
import pandas as pd
import re
import hashlib
from pathlib import Path

from src.config import RAW_DIR, PROCESSED_DIR


def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text).lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove unnecessary characters
    text = re.sub(r"[^a-zA-Z0-9\s.,!?']", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def load_datasets():

    files = list(Path(RAW_DIR).glob("*.csv"))

    if not files:
        print("No CSV datasets found in data/raw")
        return None

    all_data = []

    for file in files:

        print("Loading dataset:", file.name)

        df = pd.read_csv(file)

        df.columns = df.columns.str.lower().str.strip()

        rename = {
            "review": "review_text",
            "text": "review_text",
            "product": "product_name",
            "stars": "rating",
            "date": "review_date"
        }

        df.rename(columns=rename, inplace=True)

        if "review_text" not in df.columns:
            raise ValueError("Missing review_text column")

        if "product_name" not in df.columns:
            raise ValueError("Missing product_name column")

        if "brand" not in df.columns:
            df["brand"] = "Unknown"

        if "category" not in df.columns:
            df["category"] = "Unspecified"

        if "rating" not in df.columns:
            df["rating"] = None

        if "review_date" not in df.columns:
            df["review_date"] = None

        if "source" not in df.columns:
            df["source"] = file.stem

        df = df[
            [
                "review_text",
                "product_name",
                "brand",
                "category",
                "rating",
                "review_date",
                "source"
            ]
        ]

        all_data.append(df)

    return pd.concat(all_data, ignore_index=True)


def preprocess_data():

    data = load_datasets()

    if data is None:
        return

    print("Cleaning customer reviews...")

    data["review_text"] = data["review_text"].apply(clean_text)

    data = data.dropna(subset=["review_text", "product_name"])

    data["product_name"] = data["product_name"].astype(str).str.strip()

    data["rating"] = pd.to_numeric(
        data["rating"], errors="coerce"
    )

    data["review_date"] = pd.to_datetime(
        data["review_date"], errors="coerce"
    )

    # Remove duplicate reviews
    data["review_hash"] = data["review_text"].apply(
        lambda x: hashlib.sha256(x.encode()).hexdigest()
    )

    data.drop_duplicates(
        subset=["review_hash", "product_name"],
        inplace=True
    )

    # Generate sentiment from ratings
    def get_sentiment(rating):

        if pd.isna(rating):
            return None

        if rating <= 2:
            return "Negative"

        elif rating == 3:
            return "Neutral"

        else:
            return "Positive"

    data["sentiment"] = data["rating"].apply(get_sentiment)

    output_file = PROCESSED_DIR / "reviews_clean.csv"

    data.to_csv(output_file, index=False)

    print("Data preprocessing completed!")
    print("Total reviews:", len(data))
    print("Saved:", output_file)


if __name__ == "__main__":
    preprocess_data()
