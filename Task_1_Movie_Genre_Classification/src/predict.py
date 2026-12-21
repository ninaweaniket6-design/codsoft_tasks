"""CLI inference script for predicting movie genres from plot summaries."""

import argparse
from pathlib import Path
import joblib
import numpy as np


def predict_genre(title: str, plot: str, model_path: str | Path = "models/movie_genre_model.joblib", top_k: int = 3):
    pipeline = joblib.load(model_path)
    text = f"{title} {plot}".strip().lower()
    pred = pipeline.predict([text])[0]

    top_scores = []
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([text])[0]
        top_idx = np.argsort(probs)[::-1][:top_k]
        top_scores = [(pipeline.classes_[i], float(probs[i])) for i in top_idx]
    return pred, top_scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a movie's genre from its title and plot summary.")
    parser.add_argument("--title", type=str, default="", help="Movie title (optional)")
    parser.add_argument("--plot", type=str, required=True, help="Movie plot summary")
    parser.add_argument("--model", type=str, default="models/movie_genre_model.joblib", help="Path to saved joblib pipeline")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top genre probabilities to show")
    args = parser.parse_args()

    pred, top_scores = predict_genre(args.title, args.plot, args.model, args.top_k)
    print(f"\nPredicted Genre: {pred.upper()}")
    if top_scores:
        print("Top Confidence Scores:")
        for rank, (genre, score) in enumerate(top_scores, start=1):
            print(f"  {rank}. {genre:14s} -> {score * 100:5.2f}%")


if __name__ == "__main__":
    main()
