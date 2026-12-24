# 🛍️ Intelligent E-Commerce Review Analysis

## Project Overview
An intelligent data analytics application that analyzes customer reviews to understand customer sentiment, product performance, ratings, and purchasing feedback.

## Features
- Customer sentiment analysis
- Aspect-based sentiment analysis
- Review clustering
- Product comparison
- Customer review search
- Interactive dashboard using Streamlit
- Monthly review trend analysis
- Sentiment forecasting
- Interactive filters by category, rating, and sentiment
- Download filtered reviews as CSV
- Download dashboard summary reports

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Plotly
- Streamlit
- Scikit-learn
- TextBlob
- Sentence Transformers

## Project Structure
```text
Ecommarce_review_analysis/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── reports/
├── src/
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run

1. Clone the repository.
2. Open the project folder.
3. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

4. Run the dashboard:

```bash
python -m streamlit run app.py
```

5. Open the local URL displayed in the terminal.

## Output
The application provides interactive visualizations, sentiment insights, product comparisons, review trends, and forecasting results.

## Project Goal
To help businesses understand customer opinions and make better product and business decisions using review analytics.