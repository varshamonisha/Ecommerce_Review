import pandas as pd

# Load dataset
df = pd.read_csv("data/processed/clothing_reviews.csv")

# Display original dataset information
print("Original Dataset:")
print(df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Remove empty review text
df = df.dropna(subset=["review_text"])

# Fill missing review titles
df["review_title"] = df["review_title"].fillna("No Title")

# Fill missing review text
df["review_text"] = df["review_text"].fillna("")

# Save cleaned dataset
df.to_csv("data/processed/cleaned_reviews.csv", index=False)

print("\nData Cleaning Completed!")
print("Final Dataset Shape:", df.shape)