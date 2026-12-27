import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords
nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))

# Load datasets
fake = pd.read_csv(r"C:\Users\MEHULI\Downloads\archive (1)\Fake.csv")
true = pd.read_csv(r"C:\Users\MEHULI\Downloads\archive (1)\True.csv")

# Assign labels
fake["label"] = 0
true["label"] = 1

# Combine datasets
df = pd.concat([fake, true], ignore_index=True)

# Shuffle dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Text cleaning function
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# Clean news text
df["text"] = df["text"].apply(clean_text)

# Display results
print("PREPROCESSING COMPLETED")
print("Dataset shape:", df.shape)

print("\nOriginal-style news text after cleaning:")
print(df["text"].iloc[0][:500])

print("\nMissing values:")
print(df.isnull().sum())