import streamlit as st
import tensorflow as tf
import os

MODEL_PATH = "simple_rnn_imdb.h5"

st.write("Model exists:", os.path.exists(MODEL_PATH))

if os.path.exists(MODEL_PATH):
    st.write("File size:", os.path.getsize(MODEL_PATH), "bytes")

    with open(MODEL_PATH, "rb") as f:
        st.write("File header:", repr(f.read(32)))

from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence


# --------------------------------------------------
# LEGACY SIMPLE RNN COMPATIBILITY
# --------------------------------------------------

class CompatibleSimpleRNN(tf.keras.layers.SimpleRNN):
    """Allow loading older models that saved the removed time_major option."""

    def __init__(self, *args, **kwargs):
        kwargs.pop("time_major", None)
        super().__init__(*args, **kwargs)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MovieMind | IMDb Sentiment Analysis",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #0c0d12;
        --surface: #14161e;
        --surface-2: #191c26;
        --border: #292d3a;
        --text: #f2f3f7;
        --muted: #9298a8;
        --accent: #a394ff;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: var(--bg);
        color: var(--text);
    }

    .block-container {
        max-width: 1050px;
        padding: 2.5rem 2rem 2rem;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    .hero {
        padding: 35px 0 38px;
        border-bottom: 1px solid var(--border);
        margin-bottom: 28px;
    }

    .hero-label {
        color: var(--accent);
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 18px;
    }

    .hero h1 {
        color: var(--text);
        font-size: clamp(38px, 5vw, 55px);
        line-height: 1.1;
        font-weight: 800;
        letter-spacing: -2px;
        margin: 0 0 16px;
    }

    .hero p {
        color: var(--muted);
        font-size: 16px;
        line-height: 1.7;
        max-width: 650px;
        margin: 0;
    }

    .stats {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 14px;
        margin-bottom: 40px;
    }

    .stat {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 20px 22px;
    }

    .stat-value {
        color: var(--text);
        font-size: 23px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .stat-label {
        color: var(--muted);
        font-size: 13px;
    }

    .section-title {
        color: var(--text);
        font-size: 21px;
        font-weight: 700;
        letter-spacing: -0.5px;
        margin: 0 0 7px;
    }

    .section-description {
        color: var(--muted);
        font-size: 14px;
        margin-bottom: 18px;
    }

    textarea {
        background: var(--surface) !important;
        color: var(--text) !important;
        border: 1px solid var(--border) !important;
        border-radius: 10px !important;
        font-size: 15px !important;
    }

    textarea:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 1px var(--accent) !important;
    }

    .stButton > button {
        border-radius: 9px;
        border: 1px solid var(--border);
        background: var(--surface-2);
        color: var(--text);
        font-weight: 600;
        min-height: 43px;
        transition: all 0.2s ease;
    }

    .stButton > button:hover {
        border-color: var(--accent);
        color: white;
        background: #242236;
    }

    div.stButton > button[kind="primary"] {
        background: var(--accent);
        border: none;
        color: #11111a;
        font-weight: 700;
    }

    div.stButton > button[kind="primary"]:hover {
        background: #b0a4ff;
        color: #11111a;
    }

    .result-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 28px;
        margin-top: 20px;
        text-align: center;
    }

    .positive {
        color: #65d6a0;
        font-size: 27px;
        font-weight: 800;
    }

    .negative {
        color: #ff8290;
        font-size: 27px;
        font-weight: 800;
    }

    .footer {
        border-top: 1px solid var(--border);
        padding: 25px 0 10px;
        margin-top: 55px;
        color: var(--muted);
        font-size: 12px;
        text-align: center;
    }

    @media (max-width: 650px) {
        .block-container {
            padding: 1.5rem 1rem;
        }

        .stats {
            grid-template-columns: 1fr;
        }

        .hero h1 {
            font-size: 38px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# LOAD MODEL AND IMDb WORD INDEX
# --------------------------------------------------

@st.cache_resource
def load_resources():
    word_index = imdb.get_word_index()

    model = tf.keras.models.load_model(
        "simple_rnn_imdb.h5",
        custom_objects={
            "SimpleRNN": CompatibleSimpleRNN,
            "keras.layers.SimpleRNN": CompatibleSimpleRNN,
            "tensorflow.keras.layers.SimpleRNN": CompatibleSimpleRNN,
        },
        compile=False,
    )

    return word_index, model


try:
    with st.spinner("Loading the sentiment model..."):
        word_index, model = load_resources()
except Exception as error:
    st.error(f"Unable to load the model or IMDb word index: {error}")
    st.info(
        "Check that simple_rnn_imdb.h5 is in the repository root and "
        "that the deployed TensorFlow version is compatible with the model."
    )
    st.stop()


# --------------------------------------------------
# TEXT PREPROCESSING
# --------------------------------------------------

def preprocess_text(review):
    words = review.lower().split()

    encoded_review = [
        word_index[word] + 3 if word in word_index else 2
        for word in words
    ]

    padded_review = sequence.pad_sequences(
        [encoded_review],
        maxlen=500,
        padding="pre",
        truncating="pre",
    )

    return padded_review


# --------------------------------------------------
# SENTIMENT PREDICTION
# --------------------------------------------------

def predict_sentiment(review):
    processed_review = preprocess_text(review)

    prediction = model.predict(processed_review, verbose=0)
    positive_probability = float(prediction[0][0])

    sentiment = (
        "Positive" if positive_probability >= 0.5 else "Negative"
    )

    confidence = (
        positive_probability
        if sentiment == "Positive"
        else 1.0 - positive_probability
    )

    return sentiment, positive_probability, confidence


# --------------------------------------------------
# EXAMPLE REVIEW CALLBACKS
# --------------------------------------------------

def use_positive_example():
    st.session_state.review = (
        "This movie was absolutely amazing. The acting was brilliant "
        "and the story was wonderful."
    )


def use_negative_example():
    st.session_state.review = (
        "This movie was terrible. The acting was boring "
        "and the storyline was disappointing."
    )


# --------------------------------------------------
# HERO
# --------------------------------------------------

st.html(
    """
    <div class="hero">
        <div class="hero-label">MOVIEMIND / SENTIMENT ANALYSIS</div>
        <h1>Every review tells<br>a story.</h1>
        <p>
            Explore the sentiment behind movie reviews using a
            Simple Recurrent Neural Network trained on the IMDb dataset.
        </p>
    </div>
    """
)


# --------------------------------------------------
# PROJECT STATISTICS
# --------------------------------------------------

st.html(
    """
    <div class="stats">
        <div class="stat">
            <div class="stat-value">Simple RNN</div>
            <div class="stat-label">Model architecture</div>
        </div>
        <div class="stat">
            <div class="stat-value">50,000</div>
            <div class="stat-label">IMDb reviews in the dataset</div>
        </div>
        <div class="stat">
            <div class="stat-value">500</div>
            <div class="stat-label">Maximum review sequence length</div>
        </div>
    </div>
    """
)


# --------------------------------------------------
# REVIEW INPUT
# --------------------------------------------------

st.markdown(
    """
    <div class="section-title">Analyze a review</div>
    <div class="section-description">
        Paste a movie review below and let the model classify its sentiment.
    </div>
    """,
    unsafe_allow_html=True,
)

# Example buttons appear before the text area so callbacks update its
# session-state value safely before the next script run.
st.caption("Try an example")

example_col1, example_col2, _ = st.columns([1, 1, 3])

with example_col1:
    st.button(
        "Use positive example",
        on_click=use_positive_example,
        use_container_width=True,
    )

with example_col2:
    st.button(
        "Use negative example",
        on_click=use_negative_example,
        use_container_width=True,
    )

user_input = st.text_area(
    "Movie review",
    placeholder=(
        "Example: The movie was absolutely fantastic! "
        "The acting was brilliant and the storyline kept me engaged..."
    ),
    height=190,
    label_visibility="collapsed",
    key="review",
)

analyze_clicked = st.button(
    "Analyze sentiment →",
    type="primary",
    use_container_width=True,
)


# --------------------------------------------------
# CLASSIFICATION RESULTS
# --------------------------------------------------

if analyze_clicked:
    if not user_input.strip():
        st.warning("Please enter a movie review first.")
    else:
        try:
            with st.spinner("Analyzing the review..."):
                sentiment, score, confidence = predict_sentiment(user_input)

            st.divider()
            st.markdown(
                '<div class="section-title">Analysis result</div>',
                unsafe_allow_html=True,
            )

            if sentiment == "Positive":
                result_icon = "😊"
                result_class = "positive"
                result_label = "POSITIVE SENTIMENT"
                result_description = (
                    "The model predicts a positive movie review."
                )
            else:
                result_icon = "😞"
                result_class = "negative"
                result_label = "NEGATIVE SENTIMENT"
                result_description = (
                    "The model predicts a negative movie review."
                )

            st.markdown(
                f"""
                <div class="result-card">
                    <div style="font-size:42px; margin-bottom:12px;">
                        {result_icon}
                    </div>
                    <div class="{result_class}">{result_label}</div>
                    <p style="color:#9298a8; margin-bottom:0;">
                        {result_description}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            metric_col1, metric_col2 = st.columns(2)

            with metric_col1:
                st.metric(
                    "Positive probability",
                    f"{score * 100:.2f}%",
                )

            with metric_col2:
                st.metric(
                    "Prediction confidence",
                    f"{confidence * 100:.2f}%",
                )

            st.markdown("**Prediction confidence**")
            st.progress(confidence)

            st.caption(
                "Confidence is the model's probability for its predicted "
                "class; it is not independently verified model accuracy."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.html(
    """
    <div class="footer">
        <p>MOVIEMIND — IMDb SENTIMENT ANALYSIS</p>
        <p>Built with Python · TensorFlow · Streamlit</p>
    </div>
    """
)
