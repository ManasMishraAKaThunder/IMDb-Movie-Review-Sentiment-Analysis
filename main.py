
import streamlit as st
import numpy as np
import tensorflow as tf

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model


# --------------------------------------------------
# LEGACY SIMPLE RNN COMPATIBILITY
# --------------------------------------------------

class CompatibleSimpleRNN(tf.keras.layers.SimpleRNN):

    def __init__(self, *args, **kwargs):
        kwargs.pop("time_major", None)
        super().__init__(*args, **kwargs)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Sentiment AI | Movie Review Analyzer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #09090f 0%, #111124 55%, #10101a 100%);
    color: #f5f5f5;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Hero */

.hero {
    text-align: center;
    padding: 35px 15px 25px 15px;
}

.hero-tag {
    display: inline-block;
    background: rgba(139, 92, 246, 0.15);
    color: #bba0ff;
    border: 1px solid rgba(139, 92, 246, 0.3);
    padding: 8px 18px;
    border-radius: 30px;
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 700;
}

.hero h1 {
    font-size: clamp(35px, 5vw, 58px);
    font-weight: 800;
    margin-top: 22px;
    margin-bottom: 12px;
    background: linear-gradient(90deg, #ffffff, #a78bfa, #60a5fa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    color: #9999b5;
    font-size: 16px;
    line-height: 1.8;
}

/* Cards */

.info-card {
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 16px;
    padding: 22px;
    text-align: center;
    min-height: 110px;
}

.info-card h3 {
    color: #a78bfa;
    font-size: 25px;
    margin: 0;
}

.info-card p {
    color: #9999b5;
    font-size: 12px;
    margin-top: 8px;
}

/* Section headings */

.section-heading {
    color: #f5f5ff;
    font-size: 21px;
    font-weight: 700;
    margin-top: 35px;
    margin-bottom: 15px;
}

/* Text area */

textarea {
    background-color: #171729 !important;
    color: white !important;
    border: 1px solid #373753 !important;
    border-radius: 12px !important;
}

/* Buttons */

.stButton > button {
    background: linear-gradient(90deg, #7c3aed, #4f46e5);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-weight: 700;
    transition: 0.3s;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #6d28d9, #4338ca);
    border: none;
    transform: translateY(-2px);
}

/* Result */

.result-card {
    padding: 30px;
    border-radius: 18px;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    text-align: center;
    margin-top: 25px;
}

.positive {
    color: #4ade80;
    font-size: 35px;
    font-weight: 800;
}

.negative {
    color: #fb7185;
    font-size: 35px;
    font-weight: 800;
}

.confidence {
    color: #c4b5fd;
    font-size: 15px;
}

/* Footer */

.footer {
    text-align: center;
    color: #77778e;
    font-size: 12px;
    padding: 35px 0 10px 0;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MODEL AND DATA
# --------------------------------------------------

@st.cache_resource
def load_resources():

    word_index = imdb.get_word_index()

    reverse_word_index = {
        value: key for key, value in word_index.items()
    }

    model = load_model(
        "simple_rnn_imdb.h5",
        custom_objects={
            "SimpleRNN": CompatibleSimpleRNN,
            "keras.layers.SimpleRNN": CompatibleSimpleRNN,
        },
        compile=False
    )

    return word_index, reverse_word_index, model


try:
    word_index, reverse_word_index, model = load_resources()

except Exception as e:
    st.error(f"Unable to load model or dataset: {e}")
    st.stop()


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

def preprocess_text(text):

    words = text.lower().split()

    encoded_review = [
        word_index[word] + 3 if word in word_index else 2
        for word in words
    ]

    padded_review = sequence.pad_sequences(
        [encoded_review],
        maxlen=500
    )

    return padded_review


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict_sentiment(review):

    processed_input = preprocess_text(review)

    prediction = model.predict(
        processed_input,
        verbose=0
    )

    score = float(prediction[0][0])

    sentiment = "Positive" if score >= 0.5 else "Negative"

    confidence = score if score >= 0.5 else 1 - score

    return sentiment, score, confidence


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.markdown("""
<div class="hero">

    <span class="hero-tag">
        ✦ DEEP LEARNING PROJECT
    </span>

    <h1>MovieMind AI</h1>

    <p>
        Understand the emotions behind every movie review.
        <br>
        Powered by Deep Learning and Simple Recurrent Neural Networks.
    </p>

</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PROJECT INFORMATION
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <h3>RNN</h3>
        <p>Deep Learning Architecture</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <h3>500</h3>
        <p>Maximum Review Sequence Length</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <h3>IMDB</h3>
        <p>Movie Review Dataset</p>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# REVIEW INPUT
# --------------------------------------------------

st.markdown(
    '<div class="section-heading">🎬 Analyze Your Movie Review</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter a movie review below and let the AI analyze its sentiment."
)

user_input = st.text_area(
    "Your Review",
    placeholder="Example: The movie was absolutely fantastic! "
                "The acting was brilliant and the storyline kept me engaged...",
    height=180,
    label_visibility="collapsed",
    key="review"
)


# --------------------------------------------------
# EXAMPLE REVIEWS
# --------------------------------------------------

st.markdown("**Try an example:**")

example1, example2 = st.columns(2)

with example1:

    if st.button("✨ Positive Review"):

        st.session_state.review = (
            "This movie was absolutely amazing. "
            "The acting was brilliant and the story was wonderful."
        )

        st.rerun()


with example2:

    if st.button("🎭 Negative Review"):

        st.session_state.review = (
            "This movie was terrible. The acting was boring "
            "and the storyline was disappointing."
        )

        st.rerun()


# --------------------------------------------------
# CLASSIFICATION
# --------------------------------------------------

if st.button("🚀 Analyze Sentiment", use_container_width=True):

    if not user_input.strip():

        st.warning("Please enter a movie review first.")

    else:

        with st.spinner("AI is analyzing your review..."):

            sentiment, score, confidence = predict_sentiment(
                user_input
            )

        st.markdown("---")

        st.markdown(
            '<div class="section-heading">Analysis Results</div>',
            unsafe_allow_html=True
        )

        if sentiment == "Positive":

            st.markdown("""
            <div class="result-card">
                <div style="font-size:45px;">😊</div>
                <div class="positive">POSITIVE SENTIMENT</div>
                <p style="color:#aaa;">
                    The model predicts a positive movie review.
                </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div class="result-card">
                <div style="font-size:45px;">😞</div>
                <div class="negative">NEGATIVE SENTIMENT</div>
                <p style="color:#aaa;">
                    The model predicts a negative movie review.
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.metric(
                "Positive Probability",
                f"{score * 100:.2f}%"
            )

        with result_col2:

            st.metric(
                "Prediction Confidence",
                f"{confidence * 100:.2f}%"
            )

        st.markdown("**Prediction Confidence**")

        st.progress(confidence)

        st.caption(
            "Confidence represents the model's probability "
            "for the predicted class, not independently verified accuracy."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">

    <p>BUILT WITH ❤️ USING PYTHON & STREAMLIT</p>

    <p>
        MovieMind AI | Simple RNN | IMDB Sentiment Analysis
    </p>

</div>
""", unsafe_allow_html=True)
