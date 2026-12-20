import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/processed/sentiment_reviews.csv")

# Calculate rating counts
rating_counts = df["rating"].value_counts().sort_index()

# Display rating counts
print("Customer Rating Analysis")
print(rating_counts)

# Calculate average rating
average_rating = df["rating"].mean()
print("\nAverage Customer Rating:", round(average_rating, 2))

# Create bar chart
rating_counts.plot(kind="bar")

plt.title("Customer Rating Analysis")
plt.xlabel("Rating")
plt.ylabel("Number of Reviews")
plt.savefig("reports/rating_analysis.png")

print("\nRating Analysis Completed!")
print("Chart saved in reports folder.")