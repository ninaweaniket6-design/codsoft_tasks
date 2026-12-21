"""Interactive Streamlit Demo for Task 1: Movie Genre Classification."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Movie Genre Classifier", page_icon="🎬", layout="centered")

st.markdown("""
<style>
    .stApp { background-color: #0F1117; color: #E6EDF3; }
    .metric-card {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 16px;
    }
    .genre-badge {
        font-size: 28px;
        font-weight: 700;
        color: #58A6FF;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)

MODEL_PATH = Path(__file__).parent / "models" / "movie_genre_model.joblib"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

PRESETS = {
    "Custom Input": ("", ""),
    "Sci-Fi Example": (
        "Interstellar Voyage",
        "A crew of astronauts travels through a wormhole in deep space searching for a habitable planet to save humanity from extinction.",
    ),
    "Horror Example": (
        "Midnight at Hollow Creek",
        "After moving into an abandoned Victorian house, a young family is terrorized by a demonic spirit trapped inside the basement.",
    ),
    "Comedy Example": (
        "The Stand-Up Disaster",
        "Two broke roommates accidentally ruin a wedding and must pose as professional caterers in a hilarious chain of misunderstandings.",
    ),
    "Documentary Example": (
        "Voices of the Amazon",
        "Filmed over five years, this documentary follows indigenous tribes fighting illegal logging to protect their ancestral rainforest.",
    ),
    "Western Example": (
        "Red Canyon Showdown",
        "A lone bounty hunter rides into a lawless frontier town in 1882 to confront the outlaw gang that robbed the stagecoach.",
    ),
}

st.title("🎬 Movie Genre Classification")
st.caption("CodSoft ML Internship — Task 1 | TF-IDF (30k unigrams + bigrams) + Logistic Regression trained on 54,214 IMDb plots")

choice = st.selectbox("Load a sample movie or enter your own:", list(PRESETS.keys()))
default_title, default_plot = PRESETS[choice]

title = st.text_input("Movie Title (optional)", value=default_title, placeholder="e.g., The Dark Horizon")
plot = st.text_area("Plot Summary", value=default_plot, height=150, placeholder="Paste a movie plot summary here...")

if st.button("Predict Genre", type="primary", use_container_width=True):
    if not plot.strip():
        st.warning("Please enter a movie plot summary first.")
    elif not MODEL_PATH.exists():
        st.error(f"Model file not found at {MODEL_PATH}. Run `python src/train.py` first.")
    else:
        pipe = load_model()
        text = f"{title} {plot}".strip().lower()
        probs = pipe.predict_proba([text])[0]
        top_idx = np.argsort(probs)[::-1][:5]
        top_genre = pipe.classes_[top_idx[0]]
        top_conf = probs[top_idx[0]] * 100

        st.markdown(
            f'<div class="metric-card"><div>Predicted Genre</div>'
            f'<div class="genre-badge">{top_genre.upper()} ({top_conf:.1f}%)</div></div>',
            unsafe_allow_html=True,
        )

        chart_df = pd.DataFrame({
            "Genre": [pipe.classes_[i] for i in top_idx],
            "Confidence (%)": [round(float(probs[i]) * 100, 2) for i in top_idx],
        }).set_index("Genre")
        st.subheader("Top 5 Genre Probabilities")
        st.bar_chart(chart_df)
