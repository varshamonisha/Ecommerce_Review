import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("data/processed/cleaned_reviews.csv")

# Count ratings
rating_count = df["rating"].value_counts().sort_index()

print("Customer Rating Analysis")
print(rating_count)

# Create bar chart
plt.bar(rating_count.index, rating_count.values)

plt.title("Customer Rating Analysis")
plt.xlabel("Rating")
plt.ylabel("Number of Reviews")

plt.xticks([1, 2, 3, 4, 5])

plt.show()