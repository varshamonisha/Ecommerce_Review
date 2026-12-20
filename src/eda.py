import pandas as pd

# Load dataset
df = pd.read_csv("data/processed/cleaned_reviews.csv")

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nAvailable Columns:")
print(df.columns.tolist())

# Dataset information
print("\nDataset Information:")
print(df.info())

# Statistical summary
print("\nStatistical Summary:")
print(df.describe(include="all"))

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Rating analysis
if "rating" in df.columns:
    print("\nRating Count:")
    print(df["rating"].value_counts())

# Recommendation analysis
if "recommended_ind" in df.columns:
    print("\nRecommended Reviews:")
    print(df["recommended_ind"].value_counts())
else:
    print("\nrecommended_ind column is not available.")

print("\nEDA Completed Successfully!")