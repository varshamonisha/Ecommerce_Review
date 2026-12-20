import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("data/processed/sentiment_reviews.csv")

# Remove missing values
df = df.dropna(subset=["review_text", "sentiment"])

# Input and output
X = df["review_text"]
y = df["sentiment"]

# Convert text into numerical values
vectorizer = TfidfVectorizer(max_features=10000, stop_words="english")
X = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Model 1: Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

lr_prediction = lr_model.predict(X_test)
lr_accuracy = accuracy_score(y_test, lr_prediction)

print("LOGISTIC REGRESSION")
print("Accuracy:", lr_accuracy)
print(classification_report(y_test, lr_prediction, zero_division=0))

# Model 2: Naive Bayes
nb_model = MultinomialNB()
nb_model.fit(X_train, y_train)

nb_prediction = nb_model.predict(X_test)
nb_accuracy = accuracy_score(y_test, nb_prediction)

print("\nNAIVE BAYES")
print("Accuracy:", nb_accuracy)
print(classification_report(y_test, nb_prediction, zero_division=0))

# Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# Save trained models
joblib.dump(lr_model, "models/logistic_regression.pkl")
joblib.dump(nb_model, "models/naive_bayes.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

# Save accuracy results
with open("reports/model_comparison.txt", "w") as file:
    file.write(f"Logistic Regression Accuracy: {lr_accuracy:.4f}\n")
    file.write(f"Naive Bayes Accuracy: {nb_accuracy:.4f}\n")

print("\nBoth models trained successfully!")
print("Models saved in models folder.")