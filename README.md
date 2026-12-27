# TruthLens – Fake News Detector

TruthLens is a Streamlit app that classifies pasted news text with the repository's saved TF-IDF vectorizer and linear classifier. The current model artifact is an `SGDClassifier` configured with hinge loss (a passive-aggressive style classifier), not Logistic Regression. The training scripts also compare Logistic Regression and other estimators. The saved model is used as-is; the application does not retrain it at startup.

This is a text-pattern classifier, not a fact-checking service. Its output is not proof that a claim is true or false. Verify important claims with reliable, independent sources.

## Repository layout

```text
app.py                         Streamlit entry point
models/fake_news_model.pkl     Saved classifier
models/tfidf_vectorizer.pkl    Matching fitted TF-IDF vectorizer
models/english_stopwords.txt   Preprocessing terms used by the app
src/                           Exploratory preprocessing and training scripts
requirements.txt               Runtime dependency pins
.streamlit/config.toml         Streamlit server and theme settings
```

The model files are small and required at runtime, so keep both committed with the app. Training datasets are not required to run the deployed application. Do not add private datasets, credentials, or `.streamlit/secrets.toml` to Git.

## Run locally

Use Python 3.12, which matches the environment used to check the saved model artifacts.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### macOS or Linux

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Paste an English article and select **Analyze article**. Empty, non-English-only, and very long inputs are rejected with guidance. Each prediction should show a Fake News or Real News result; model loading and inference errors are surfaced in the app.

## Deploy to Streamlit Community Cloud

1. Push the project to a GitHub repository that Streamlit Community Cloud can access. Include `app.py`, `requirements.txt`, and both `.pkl` files plus `english_stopwords.txt` under `models/`.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub and authorize access to the repository.
3. Select **Create app**, then choose the repository, branch, and `app.py` as the main file path.
4. In the app's advanced settings, select Python 3.12 if a Python version selector is shown. The dependency pins are matched to the checked artifact environment.
5. Select **Deploy** and wait for the build. Open the public app URL and test one article and one blank submission.
6. If deployment fails, open the app's **Manage app** logs, correct the reported build/runtime issue, push the fix, and redeploy.

No secrets or environment variables are needed for this app. Deployment is complete only after the Community Cloud app starts successfully and an article returns a classification. This repository setup alone does not deploy the app.

## Model artifact compatibility

The `.pkl` files are loaded using joblib and were produced with scikit-learn 1.10.0. Keep `scikit-learn` pinned to that version unless the model is deliberately re-exported and checked with a different version. The classifier and vectorizer must remain paired and have matching feature counts. The app checks this at startup.

The analysis scripts under `src/` are for the original training workflow and currently reference local dataset locations in some files. They are not imported by the deployed app. To retrain elsewhere, update those dataset paths to the location of your local data and keep private data out of Git.
