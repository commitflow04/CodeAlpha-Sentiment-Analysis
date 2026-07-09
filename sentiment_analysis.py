import os
import pandas as pd
import matplotlib.pyplot as plt
from textblob import TextBlob

# -----------------------------
# Create images folder
# -----------------------------
os.makedirs("images", exist_ok=True)

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("data/reviews.csv")

print("=" * 60)
print("SENTIMENT ANALYSIS PROJECT")
print("=" * 60)

# -----------------------------
# Function
# -----------------------------
def analyze_sentiment(review):

    polarity = TextBlob(review).sentiment.polarity

    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# -----------------------------
# Predict Sentiment
# -----------------------------
df["Sentiment"] = df["Review"].apply(analyze_sentiment)

# -----------------------------
# Save CSV
# -----------------------------
df.to_csv("data/reviews_with_sentiment.csv", index=False)

print("\nSentiment Counts:\n")
print(df["Sentiment"].value_counts())

# -----------------------------
# Bar Chart
# -----------------------------
counts = df["Sentiment"].value_counts()

plt.figure(figsize=(7,5))
plt.bar(counts.index, counts.values)

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")

plt.tight_layout()
plt.savefig("images/sentiment_bar_chart.png")
plt.show()

# -----------------------------
# Pie Chart
# -----------------------------
plt.figure(figsize=(6,6))

plt.pie(
    counts.values,
    labels=counts.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Sentiment Percentage")

plt.tight_layout()
plt.savefig("images/sentiment_pie_chart.png")
plt.show()

print("\n" + "=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 60)

print("CSV Saved:")
print("data/reviews_with_sentiment.csv")

print("\nCharts Saved:")
print("images/sentiment_bar_chart.png")
print("images/sentiment_pie_chart.png")