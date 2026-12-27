# 🔎 TruthLens — AI News Intelligence

<p align="center">
  <b>See beyond the headlines. Explore news text patterns with machine learning.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-1.69.0-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/NLP-TF--IDF-7C3AED" alt="TF-IDF">
  <img src="https://img.shields.io/badge/ML-scikit--learn-orange" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Status-Deployable-brightgreen" alt="Status">
</p>

---

## ✨ About the Project

**TruthLens** is a Streamlit-based Fake News Detection application. It accepts pasted English news text, preprocesses it, converts it into numerical features using a saved **TF-IDF vectorizer**, and classifies it using a trained **SGDClassifier with hinge loss**.

The application loads its existing model artifacts from the repository. It does not retrain the model when the app starts.

> **Important:** TruthLens is an educational machine-learning text classifier, not a fact-checking service. A prediction is not proof that a story is true or false. Always verify important claims with reliable, independent sources.

## 🚀 Features

- 📰 **News classification** — submit article text and receive a Fake News or Real News model classification.
- 🧹 **Text preprocessing** — lowercase conversion, URL and punctuation removal, and stopword filtering.
- 🧠 **Saved ML pipeline** — uses the repository's fitted TF-IDF vectorizer and trained classifier.
- 📊 **Analytics dashboard** — view dataset distribution, model metrics, model comparison, and confusion matrix.
- 🛡️ **Input checks** — handles empty input, very long text, and text that becomes empty after preprocessing.
- 🎨 **Streamlit interface** — dark navy and indigo design with responsive cards, tabs, and charts.

## 🧰 Tech Stack

| Tool | Role |
|---|---|
| Python | Application and ML workflow |
| Streamlit | Interactive web application |
| Scikit-learn | TF-IDF and machine-learning classifier |
| Joblib | Loading serialized model artifacts |
| Pandas | Dataset and analytics tables |
| Plotly | Interactive charts |
| Regular expressions | Text cleaning |

## 🧠 Dataset

The project uses a labelled dataset of **44,898 news articles**.

| Label | Number of articles |
|---|---:|
| Fake News | 23,481 |
| Real News | 21,417 |
| **Total** | **44,898** |

The app's analytics view reports a 50,000-feature TF-IDF vocabulary.

## 📈 Model Performance

The analytics dashboard reports the following held-out test results for the selected **SGDClassifier** model:

| Metric | Reported score |
|---|---:|
| Accuracy | **99.72%** |
| Precision | **99.63%** |
| Recall | **99.79%** |
| F1-score | **99.71%** |

The dashboard also compares Logistic Regression, Multinomial Naive Bayes, Decision Tree, and SGDClassifier.

*These are project-reported evaluation results on a random held-out split. Performance on newer, unseen, or differently sourced articles may be lower. High test accuracy does not establish factual accuracy or eliminate dataset bias.*

## 🗂️ Project Structure

```text
Fake-news-detector/
│
├── .streamlit/
│   └── config.toml              # Streamlit configuration and theme
│
├── models/
│   ├── fake_news_model.pkl      # Saved trained classifier
│   ├── tfidf_vectorizer.pkl     # Fitted TF-IDF vectorizer
│   └── english_stopwords.txt    # Stopwords used by preprocessing
│
├── src/                         # Training and exploration scripts
│
├── app.py                       # Main Streamlit application
├── requirements.txt             # Runtime dependencies
├── README.md
└── .gitignore
```

The model and vectorizer are a matched pair and both are required at runtime. Keep the model artifacts committed to the repository. The training datasets are not required to run the deployed app. Do not commit private datasets, credentials, or Streamlit secrets.

## ⚙️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/mehulikhanra904-prog/Fake-news-detector.git
cd Fake-news-detector
```

### 2. Create a virtual environment

**Windows PowerShell**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Launch TruthLens

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal, paste an English news article into the **News Detection** tab, and select **Analyze article**.

**Python version:** Use Python 3.12 for the environment targeted by this project. The serialized model artifacts are documented as having been created with scikit-learn 1.10.0, so keep the pinned dependency version aligned unless you deliberately retrain/re-export and validate the artifacts.

## ☁️ Deploy on Streamlit Community Cloud

1. Push the latest project files to your GitHub repository.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
3. Choose **Create app**.
4. Select this repository, the `main` branch, and `app.py` as the main file path.
5. Select Python 3.12 in advanced settings if the version selector is available.
6. Click **Deploy** and wait for the app to build.
7. Test the deployed app with a normal article and an empty submission.

If deployment fails, inspect the app logs in **Manage app**, resolve the reported issue, push the fix, and redeploy. No API keys or environment secrets are required by the current application.

## ⚠️ Limitations

- The classifier recognizes patterns learned from its training dataset; it does not independently verify claims.
- It may misclassify satire, opinion, mixed-accuracy reporting, or unfamiliar writing styles.
- The current preprocessing is designed for English text.
- The dataset and random test split may not represent current news or real-world distribution.
- A model score should not be interpreted as the probability that an article is factually true.

## 🔭 Future Improvements

- Add explainable signals that show which text patterns influenced a prediction.
- Evaluate on newer, source-separated datasets to test generalization.
- Add confidence calibration and clearer uncertainty communication.
- Expand multilingual support and investigate dataset bias.
- Add automated tests for preprocessing, model loading, and predictions.

## 👩‍💻 Author

**Mehuli Khanra**  
B.Tech Computer Science & Engineering (2025–2029)  
Aspiring AI/ML, GenAI & Agentic AI Engineer

<p>
  <a href="https://github.com/mehulikhanra904-prog">GitHub</a> ·
  <a href="https://www.linkedin.com/in/mehuli-khanra-736964390/">LinkedIn</a> ·
  <a href="https://x.com/MEHULIKHAN2006">X</a>
</p>

---

<p align="center">
  <i>Built with Python, machine learning, and curiosity.</i> ✨
</p>
