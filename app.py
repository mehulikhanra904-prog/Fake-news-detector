import streamlit as st
import joblib
import re
import time
import pandas as pd
import plotly.express as px
from pathlib import Path

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="TruthLens | AI News Intelligence",
    page_icon="🔮",
    layout="wide"
)

# ==========================================
# PREMIUM CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

.stApp {
    background:
        radial-gradient(ellipse at 10% 10%, #172554 0%, transparent 35%),
        radial-gradient(ellipse at 90% 15%, #312e81 0%, transparent 30%),
        #080d1b;
    color: #f8fafc;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu, footer {
    visibility: hidden;
}

/* HERO */

.hero {
    padding: 48px;
    border-radius: 25px;
    background: linear-gradient(120deg, #172554, #3730a3, #111827);
    border: 1px solid rgba(129,140,248,.35);
    box-shadow: 0 20px 70px rgba(0,0,0,.35);
    position: relative;
    overflow: hidden;
    animation: enter .8s ease;
}

.hero:after {
    content: "";
    position: absolute;
    width: 250px;
    height: 250px;
    right: -60px;
    top: -100px;
    border-radius: 50%;
    background: #818cf8;
    filter: blur(90px);
    opacity: .35;
    animation: float 5s infinite alternate;
}

.hero h1 {
    font-family: 'Space Grotesk';
    font-size: 52px;
    font-weight: 700;
    color: white;
    margin-bottom: 5px;
}

.hero p {
    color: #c7d2fe;
    font-size: 16px;
    position: relative;
    z-index: 1;
}

.badge {
    display: inline-block;
    padding: 7px 15px;
    border-radius: 30px;
    background: rgba(99,102,241,.2);
    border: 1px solid #6366f1;
    color: #c7d2fe;
    font-size: 12px;
    letter-spacing: 1px;
    margin-bottom: 15px;
}

/* CARDS */

.custom-card {
    background: linear-gradient(145deg,#17233d,#10192d);
    padding: 25px;
    border-radius: 18px;
    border: 1px solid #334155;
    transition: .3s ease;
    margin-bottom: 15px;
}

.custom-card:hover {
    transform: translateY(-5px);
    border-color: #818cf8;
    box-shadow: 0 15px 35px rgba(79,70,229,.2);
}

.card-label {
    color: #94a3b8;
    font-size: 13px;
}

.card-value {
    color: #c4b5fd;
    font-size: 27px;
    font-weight: 800;
    font-family: 'Space Grotesk';
}

/* HEADINGS */

.section-heading {
    font-family: 'Space Grotesk';
    font-size: 27px;
    color: #c4b5fd;
    font-weight: 700;
    margin: 30px 0 15px;
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    background: #111b31;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 8px;
    gap: 10px;
}

.stTabs [data-baseweb="tab"] {
    color: #cbd5e1;
    border-radius: 10px;
    transition: .3s;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(100deg,#4f46e5,#7c3aed);
    color: white;
}

/* INPUT */

.stTextArea textarea {
    background: #111b31 !important;
    color: white !important;
    border: 1px solid #475569 !important;
    border-radius: 15px !important;
    padding: 18px !important;
    font-size: 15px !important;
}

.stTextArea textarea:focus {
    border-color: #818cf8 !important;
    box-shadow: 0 0 15px rgba(99,102,241,.2) !important;
}

/* BUTTON */

.stButton button {
    background: linear-gradient(100deg,#4f46e5,#7c3aed);
    color: white;
    border: 1px solid #818cf8;
    border-radius: 12px;
    min-height: 50px;
    font-weight: 700;
    transition: .3s;
}

.stButton button:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 25px rgba(99,102,241,.35);
    color: white;
}

/* METRICS */

div[data-testid="stMetric"] {
    background: #17233d;
    padding: 20px;
    border-radius: 16px;
    border: 1px solid #334155;
    transition: .3s;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    border-color: #818cf8;
}

div[data-testid="stMetricValue"] {
    color: #c4b5fd;
    font-family: 'Space Grotesk';
}

/* RESULT */

.result-card {
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    margin-top: 20px;
    animation: enter .7s ease;
}

.fake-result {
    background: linear-gradient(120deg,#450a0a,#7f1d1d);
    border: 1px solid #ef4444;
}

.real-result {
    background: linear-gradient(120deg,#064e3b,#065f46);
    border: 1px solid #10b981;
}

.result-card h2 {
    color: white;
    font-size: 30px;
    font-family: 'Space Grotesk';
}

.result-card p {
    color: #e2e8f0;
}

/* FOOTER */

.footer {
    text-align: center;
    color: #64748b;
    border-top: 1px solid #263449;
    padding: 30px;
    margin-top: 50px;
}

/* ANIMATIONS */

@keyframes enter {
    from {
        opacity: 0;
        transform: translateY(20px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes float {
    from { transform: translate(0,0); }
    to { transform: translate(-50px,40px); }
}

@media (max-width: 768px) {
    .hero { padding: 28px; }
    .hero h1 { font-size: 36px; }
}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation: none !important;
        transition: none !important;
    }
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    app_dir = Path(__file__).resolve().parent
    model_path = app_dir / "models" / "fake_news_model.pkl"
    vectorizer_path = app_dir / "models" / "tfidf_vectorizer.pkl"
    missing = [path.name for path in (model_path, vectorizer_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required model artifact(s) are missing from the models/ directory: "
            + ", ".join(missing)
        )

    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    if not hasattr(model, "predict") or not hasattr(vectorizer, "transform"):
        raise TypeError("The saved model artifacts do not support prediction.")
    if getattr(model, "n_features_in_", None) != len(vectorizer.vocabulary_):
        raise ValueError("The model and TF-IDF vectorizer feature counts do not match.")
    return model, vectorizer

try:
    model, vectorizer = load_model()
except (OSError, ValueError, TypeError, EOFError, ImportError) as exc:
    st.error(f"TruthLens could not load its model artifacts: {exc}")
    st.info("Confirm that both model files are present in the repository's models/ folder.")
    st.stop()

# ==========================================
# PREPROCESSING
# ==========================================

@st.cache_resource
def load_stopwords():
    stopwords_path = Path(__file__).resolve().parent / "models" / "english_stopwords.txt"
    if not stopwords_path.is_file():
        raise FileNotFoundError(f"Required preprocessing file is missing: {stopwords_path.name}")
    return set(stopwords_path.read_text(encoding="utf-8").splitlines())

stop_words = load_stopwords()

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)


# ==========================================
# HERO
# ==========================================

st.markdown("""
<div class="hero">
    <div class="badge">✦ AI-POWERED NEWS INTELLIGENCE</div>
    <h1>TruthLens.</h1>
    <p>See beyond the headlines. Analyze news with machine learning.</p>
    <p>Natural Language Processing · TF-IDF · Machine Learning</p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# OVERVIEW CARDS
# ==========================================

st.markdown('<div class="section-heading">Platform Overview</div>',
            unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="custom-card">
        <div class="card-label">TOTAL DATASET</div>
        <div class="card-value">44,898</div>
        <p>News articles used for training and testing</p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="custom-card">
        <div class="card-label">FEATURE EXTRACTION</div>
        <div class="card-value">50K</div>
        <p>TF-IDF vocabulary features</p>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="custom-card">
        <div class="card-label">BEST TEST F1 SCORE</div>
        <div class="card-value">99.71%</div>
        <p>Random held-out test split</p>
    </div>
    """, unsafe_allow_html=True)


# ==========================================
# NAVIGATION
# ==========================================

tab1, tab2, tab3 = st.tabs([
    "🔍 News Detection",
    "📊 Analytics",
    "✦ About TruthLens"
])


# ==========================================
# NEWS DETECTION
# ==========================================

with tab1:

    st.markdown('<div class="section-heading">Analyze an Article</div>',
                unsafe_allow_html=True)

    st.write("Paste a news article to analyze its text patterns.")

    news_text = st.text_area(
        "NEWS CONTENT",
        height=230,
        placeholder="Paste your complete news article here..."
    )

    if st.button("Analyze article", icon=":material/search:", width="stretch"):

        if not news_text.strip():
            st.warning("Please enter an article first.")
        elif len(news_text) > 100_000:
            st.warning("Please keep the article under 100,000 characters.")

        else:
            cleaned = clean_text(news_text)

            if not cleaned.strip():
                st.warning("Please enter meaningful English text.")

            else:
                try:
                    with st.status("Analyzing article...", expanded=True) as status:
                        st.write("Cleaning and processing text...")
                        features = vectorizer.transform([cleaned])

                        st.write("Running machine learning classification...")
                        prediction = model.predict(features)[0]
                        if prediction not in (0, 1):
                            raise ValueError(f"Unexpected model output: {prediction!r}")

                        result_label = "Fake News" if prediction == 0 else "Real News"
                        st.session_state.prediction_history.append({
                            "Article": news_text.strip(),
                            "Prediction": result_label,
                            "Analyzed At": time.strftime("%d-%m-%Y %H:%M:%S")
                        })

                        status.update(
                            label="Analysis completed",
                            state="complete",
                            expanded=False,
                        )
                except (ValueError, TypeError, RuntimeError) as exc:
                    st.error(f"Analysis failed. Please try a different article. Details: {exc}")
                    st.stop()

                if prediction == 0:
                    st.markdown("""
                    <div class="result-card fake-result">
                        <h2>⚠ FAKE NEWS PATTERN</h2>
                        <p>The model classified this article as Fake News.</p>
                    </div>
                    """, unsafe_allow_html=True)

                else:
                    st.markdown("""
                    <div class="result-card real-result">
                        <h2>✓ REAL NEWS PATTERN</h2>
                        <p>The model classified this article as Real News.</p>
                    </div>
                    """, unsafe_allow_html=True)

                st.info(
                    "This is a machine-learning classification, not "
                    "independent fact verification. Always verify claims "
                    "using reliable sources."
                )



# ==========================================
# ANALYTICS DASHBOARD
# ==========================================

with tab2:

    st.markdown(
        '<div class="section-heading">Analytics Dashboard</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Explore dataset statistics, model performance "
        "and classification results."
    )

    # --------------------------------------
    # PERFORMANCE METRICS
    # --------------------------------------

    st.markdown("### 🏆 Best Model Performance")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Accuracy", "99.72%")
    m2.metric("Precision", "99.63%")
    m3.metric("Recall", "99.79%")
    m4.metric("F1 Score", "99.71%")

    st.info(
        "Best model: Passive-Aggressive-style SGDClassifier"
    )

    st.divider()

    # --------------------------------------
    # DATASET DISTRIBUTION
    # --------------------------------------

    st.markdown("### 📊 Dataset Distribution")

    dataset = pd.DataFrame({
        "Category": ["Fake News", "Real News"],
        "Articles": [23481, 21417]
    })

    col1, col2 = st.columns(2)

    with col1:

        fig_dataset = px.pie(
            dataset,
            names="Category",
            values="Articles",
            hole=0.55,
            title="Fake vs Real Articles",
            color="Category",
            color_discrete_map={
                "Fake News": "#f87171",
                "Real News": "#34d399"
            }
        )

        fig_dataset.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0"
        )

        st.plotly_chart(
            fig_dataset,
            width="stretch"
        )

    with col2:

        st.markdown("#### Dataset Summary")

        st.metric("Total Articles", "44,898")
        st.metric("Fake Articles", "23,481")
        st.metric("Real Articles", "21,417")

        st.caption(
            "Dataset used for training and evaluation."
        )

    st.divider()

    # --------------------------------------
    # MODEL COMPARISON
    # --------------------------------------

    st.markdown("### 🤖 Model Comparison")

    comparison = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Multinomial Naive Bayes",
            "Decision Tree",
            "SGDClassifier"
        ],

        "Accuracy": [
            98.99, 96.29, 99.70, 99.72
        ],

        "F1 Score": [
            98.94, 96.11, 99.68, 99.71
        ],

        "Precision": [
            98.52, 96.25, 99.67, 99.63
        ],

        "Recall": [
            99.37, 95.96, 99.70, 99.79
        ]
    })

    fig_comparison = px.bar(
        comparison,
        x="Model",
        y=["Accuracy", "F1 Score"],
        barmode="group",
        title="Accuracy vs F1 Score",
        labels={
            "value": "Performance (%)",
            "variable": "Metric"
        },
        color_discrete_sequence=[
            "#818cf8",
            "#22d3ee"
        ]
    )

    fig_comparison.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e2e8f0",
        yaxis_range=[90, 101]
    )

    st.plotly_chart(
        fig_comparison,
        width="stretch"
    )

    st.markdown("#### Detailed Model Metrics")

    st.dataframe(
        comparison,
        hide_index=True,
        width="stretch"
    )

    st.divider()

    # --------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------

    st.markdown("### 🎯 Confusion Matrix")

    matrix = pd.DataFrame(
        [[4680, 16], [9, 4275]],
        index=["Actual Fake", "Actual Real"],
        columns=["Predicted Fake", "Predicted Real"]
    )

    fig_matrix = px.imshow(
        matrix,
        text_auto=True,
        color_continuous_scale="Purples",
        title="SGDClassifier Classification Results",
        labels={
            "x": "Predicted Label",
            "y": "Actual Label",
            "color": "Articles"
        }
    )

    fig_matrix.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#e2e8f0"
    )

    st.plotly_chart(
        fig_matrix,
        width="stretch"
    )

    st.caption(
        "Metrics are from a random held-out test split. "
        "Independent source-based and time-based testing "
        "is still necessary. High test accuracy does not "
        "establish objective truth."
    )
