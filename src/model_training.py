import pandas as pd
import re
import nltk

from nltk.corpus import stopwords

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# STEP 1: DOWNLOAD STOPWORDS
# ==========================================

nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))

# ==========================================
# STEP 2: LOAD DATASETS
# ==========================================

print("Loading datasets...")

fake = pd.read_csv(
    r"C:\Users\MEHULI\Downloads\archive (1)\Fake.csv"
)

true = pd.read_csv(
    r"C:\Users\MEHULI\Downloads\archive (1)\True.csv"
)

# ==========================================
# STEP 3: ASSIGN LABELS
# ==========================================

fake["label"] = 0
true["label"] = 1

# ==========================================
# STEP 4: COMBINE DATASETS
# ==========================================

df = pd.concat([fake, true], ignore_index=True)

df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

print("Dataset loaded successfully!")
print("Total articles:", len(df))

# ==========================================
# STEP 5: TEXT PREPROCESSING
# ==========================================

def clean_text(text):

    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove punctuation and special characters
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove stopwords
    words = text.split()

    words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(words)


print("\nCleaning news articles...")

df["text"] = df["text"].apply(clean_text)

# ==========================================
# STEP 6: SEPARATE FEATURES AND LABELS
# ==========================================

X = df["text"]
y = df["label"]

# ==========================================
# STEP 7: TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# ==========================================
# STEP 8: TF-IDF VECTORIZATION
# ==========================================

print("\nApplying TF-IDF...")

tfidf = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X_train_tfidf = tfidf.fit_transform(X_train)

X_test_tfidf = tfidf.transform(X_test)

print("TF-IDF completed!")
print("Training matrix:", X_train_tfidf.shape)
print("Testing matrix:", X_test_tfidf.shape)

# ==========================================
# STEP 9: DEFINE MACHINE LEARNING MODELS
# ==========================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Multinomial Naive Bayes": MultinomialNB(),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=30,
        min_samples_split=10,
        random_state=42
    ),

    # Passive-Aggressive learning using SGDClassifier
    "Passive Aggressive": SGDClassifier(
        loss="hinge",
        penalty=None,
        learning_rate="pa1",
        eta0=1.0,
        max_iter=1000,
        random_state=42
    )
}

# ==========================================
# STEP 10: TRAIN AND EVALUATE MODELS
# ==========================================

results = []

trained_models = {}

for name, model in models.items():

    print("\n" + "=" * 45)
    print("Training:", name)
    print("=" * 45)

    # Train model
    model.fit(X_train_tfidf, y_train)

    # Predictions
    predictions = model.predict(X_test_tfidf)

    # Evaluation metrics
    accuracy = accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test, predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        zero_division=0
    )

    # Store results
    results.append({
        "Model": name,
        "Accuracy (%)": round(accuracy * 100, 2),
        "Precision (%)": round(float(precision) * 100, 2),
        "Recall (%)": round(float(recall) * 100, 2),
        "F1 Score (%)": round(float(f1) * 100, 2)
    })

    trained_models[name] = model

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(float(precision) * 100, 2), "%")
    print("Recall:", round(float(recall) * 100, 2), "%")
    print("F1 Score:", round(float(f1) * 100, 2), "%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Fake News", "Real News"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))


# ==========================================
# STEP 11: MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score (%)",
    ascending=False
)

print("\n")
print("=" * 65)
print("          FINAL MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

# ==========================================
# STEP 12: SELECT BEST MODEL
# ==========================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest model based on F1 Score:", best_model_name)

# ==========================================
# STEP 13: SAVE TRAINED MODEL
# ==========================================

import os
import joblib

# Create models directory
os.makedirs("models", exist_ok=True)

# Save best model
joblib.dump(best_model, "models/fake_news_model.pkl")

# Save TF-IDF vectorizer
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")

print("\nModel saved successfully!")
print("Saved: models/fake_news_model.pkl")
print("Saved: models/tfidf_vectorizer.pkl")

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")