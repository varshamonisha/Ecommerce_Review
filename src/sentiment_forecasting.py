import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Load dataset
df = pd.read_csv("data/processed/amazon_reviews_cleaned.csv")

df["review_date"] = pd.to_datetime(
    df["review_date"], errors="coerce"
)

df = df.dropna(subset=["review_date"])

# Extract monthly sentiment counts
df["month"] = df["review_date"].dt.to_period("M")

monthly = pd.crosstab(df["month"], df["sentiment"])

for sentiment in ["Positive", "Negative", "Neutral"]:
    if sentiment not in monthly.columns:
        monthly[sentiment] = 0

# Fill missing months
all_months = pd.period_range(
    monthly.index.min(),
    monthly.index.max(),
    freq="M"
)

monthly = monthly.reindex(all_months, fill_value=0)

# Keep latest 12 months
monthly = monthly.tail(12)

os.makedirs("reports", exist_ok=True)

# Forecast using the average of the latest 3 months
results = {}

for column in ["Positive", "Negative", "Neutral"]:

    recent_values = monthly[column].tail(3)

    average = recent_values.mean()

    predictions = np.full(6, average)

    results[column] = predictions

    print(f"\n{column} Forecast:")
    print(np.round(predictions))

# Calculate total forecast
results["Total"] = (
    results["Positive"]
    + results["Negative"]
    + results["Neutral"]
)

# Future months
future_months = pd.period_range(
    start=monthly.index[-1] + 1,
    periods=6,
    freq="M"
)

forecast_df = pd.DataFrame(
    results,
    index=future_months
)

forecast_df.index.name = "Month"

# Save forecast
forecast_df.to_csv("reports/sentiment_forecast.csv")

print("\nFuture Sentiment Forecast:")
print(forecast_df.round(0))

# Generate charts
for column in ["Positive", "Negative", "Neutral", "Total"]:

    plt.figure(figsize=(12, 5))

    plt.plot(
        monthly.index.astype(str),
        monthly[column] if column != "Total"
        else monthly[["Positive", "Negative", "Neutral"]].sum(axis=1),
        marker="o",
        label="Actual"
    )

    plt.plot(
        future_months.astype(str),
        forecast_df[column],
        marker="o",
        linestyle="--",
        label="Forecast"
    )

    plt.title(f"{column} Sentiment Forecast")
    plt.xlabel("Month")
    plt.ylabel("Review Count")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()

    plt.savefig(f"reports/{column.lower()}_forecast.png")
    plt.close()

print("\nSentiment Forecasting Completed Successfully!")
print("Forecast files saved in reports folder.")