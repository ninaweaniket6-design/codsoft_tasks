"""End-to-end training, benchmarking, and artifact generation for Task 1: Movie Genre Classification."""

import argparse
import os
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from preprocess import build_feature_text, load_labeled_dataset, load_test_dataset


def configure_dark_plot_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#0F1117",
        "axes.facecolor": "#161B22",
        "axes.edgecolor": "#30363D",
        "axes.labelcolor": "#E6EDF3",
        "text.color": "#E6EDF3",
        "xtick.color": "#C9D1D9",
        "ytick.color": "#C9D1D9",
        "grid.color": "#21262D",
        "font.family": "DejaVu Sans",
    })


def save_plots(
    train_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    y_test: np.ndarray,
    best_preds: np.ndarray,
    best_name: str,
    plots_dir: Path,
) -> None:
    configure_dark_plot_style()
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Genre distribution
    top15 = train_df["genre"].value_counts().head(15)[::-1]
    fig, ax = plt.subplots(figsize=(10, 6), dpi=160)
    colors = ["#238636" if i >= 12 else "#388BFD" if i >= 8 else "#6E7681" for i in range(len(top15))]
    bars = ax.barh(top15.index, top15.values, color=colors, height=0.72)
    ax.set_title(f"Top 15 Movie Genres in Training Dataset (n = {len(train_df):,})", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Number of Movies", fontsize=11)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar in bars:
        w = bar.get_width()
        pct = 100.0 * w / len(train_df)
        ax.text(w + 180, bar.get_y() + bar.get_height() / 2, f"{int(w):,} ({pct:.1f}%)",
                va="center", ha="left", fontsize=9.5, color="#E6EDF3")
    ax.set_xlim(0, top15.max() * 1.18)
    plt.tight_layout()
    plt.savefig(plots_dir / "genre_distribution.png", dpi=160)
    plt.close()

    # 2. Model comparison
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=160)
    x = np.arange(len(metrics_df))
    width = 0.25
    b1 = ax.bar(x - width, metrics_df["Accuracy"] * 100, width, label="Accuracy (%)", color="#388BFD")
    b2 = ax.bar(x, metrics_df["Weighted F1"] * 100, width, label="Weighted F1 (%)", color="#3FB950")
    b3 = ax.bar(x + width, metrics_df["Macro F1"] * 100, width, label="Macro F1 (%)", color="#D29922")
    ax.set_title(f"Classifier Benchmark on Official IMDb Test Set (n = {len(y_test):,})", fontsize=14, fontweight="bold", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df["Model"], fontsize=10)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_ylim(0, 75)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#0F1117", edgecolor="#30363D", fontsize=10)
    for group in (b1, b2, b3):
        for bar in group:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=8.5, color="#E6EDF3")
    plt.tight_layout()
    plt.savefig(plots_dir / "model_comparison.png", dpi=160)
    plt.close()

    # 3. Confusion matrix (Top 10 genres)
    top10 = train_df["genre"].value_counts().head(10).index.tolist()
    mask = np.isin(y_test, top10) & np.isin(best_preds, top10)
    cm = confusion_matrix(y_test[mask], best_preds[mask], labels=top10, normalize="true")
    fig, ax = plt.subplots(figsize=(9.5, 8), dpi=160)
    sns.heatmap(
        cm * 100,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        xticklabels=top10,
        yticklabels=top10,
        cbar_kws={"label": "Recall (%)"},
        linewidths=0.4,
        linecolor="#0F1117",
        ax=ax,
    )
    ax.set_title(f"Normalized Confusion Matrix — Top 10 Genres ({best_name})", fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Predicted Genre", fontsize=11)
    ax.set_ylabel("Actual Genre", fontsize=11)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrix.png", dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark Movie Genre Classifiers.")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing train_data.txt, test_data.txt, test_data_solution.txt")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory to save metrics and predictions")
    parser.add_argument("--model-dir", type=str, default="models", help="Directory to save trained model pipeline")
    parser.add_argument("--plots-dir", type=str, default="plots", help="Directory to save evaluation charts")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    plots_dir = Path(args.plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading datasets...")
    train_df = load_labeled_dataset(data_dir / "train_data.txt")
    test_df = load_test_dataset(data_dir / "test_data.txt")
    sol_df = load_labeled_dataset(data_dir / "test_data_solution.txt")
    print(f"      Train: {len(train_df):,} | Test: {len(test_df):,} | Genres: {train_df['genre'].nunique()}")

    X_train_text = build_feature_text(train_df)
    X_test_text = build_feature_text(test_df)
    y_train = train_df["genre"].values
    y_test = sol_df["genre"].values

    print("[2/4] Fitting TF-IDF vectorizer (30,000 unigram + bigram features)...")
    tfidf = TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        min_df=3,
        token_pattern=r"(?u)\b[a-z]{2,}\b",
    )
    X_train_vec = tfidf.fit_transform(X_train_text)
    X_test_vec = tfidf.transform(X_test_text)

    classifiers = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.1),
        "Logistic Regression": LogisticRegression(C=3.0, solver="saga", tol=1e-2, max_iter=100, random_state=42),
        "Linear SVM": LinearSVC(C=0.35, dual=True, random_state=42),
        "Linear SVM (Balanced)": LinearSVC(C=0.25, class_weight="balanced", dual=True, random_state=42),
    }

    print("[3/4] Benchmarking classifiers...")
    rows = []
    trained = {}
    preds_map = {}

    for name, clf in classifiers.items():
        t0 = time.time()
        clf.fit(X_train_vec, y_train)
        preds = clf.predict(X_test_vec)
        elapsed = time.time() - t0

        acc = accuracy_score(y_test, preds)
        w_prec = precision_score(y_test, preds, average="weighted", zero_division=0)
        w_rec = recall_score(y_test, preds, average="weighted", zero_division=0)
        w_f1 = f1_score(y_test, preds, average="weighted", zero_division=0)
        m_f1 = f1_score(y_test, preds, average="macro", zero_division=0)

        rows.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Weighted Precision": round(w_prec, 4),
            "Weighted Recall": round(w_rec, 4),
            "Weighted F1": round(w_f1, 4),
            "Macro F1": round(m_f1, 4),
            "Train+Eval Time (s)": round(elapsed, 2),
        })
        trained[name] = clf
        preds_map[name] = preds
        print(f"      {name:25s} | Acc: {acc:.4f} | Weighted F1: {w_f1:.4f} | Macro F1: {m_f1:.4f} | {elapsed:.2f}s")

    metrics_df = pd.DataFrame(rows).sort_values("Accuracy", ascending=False).reset_index(drop=True)
    metrics_df.to_csv(out_dir / "model_comparison.csv", index=False)

    best_name = metrics_df.loc[0, "Model"]
    best_clf = trained[best_name]
    best_preds = preds_map[best_name]

    print(f"[4/4] Saving best model ({best_name}), reports, predictions, and plots...")
    if hasattr(tfidf, "stop_words_"):
        tfidf.stop_words_ = None
    best_pipeline = Pipeline([("tfidf", tfidf), ("clf", best_clf)])
    joblib.dump(best_pipeline, model_dir / "movie_genre_model.joblib", compress=6)

    report = classification_report(y_test, best_preds, digits=4, zero_division=0)
    with open(out_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Best Model: {best_name}\n")
        f.write(f"Test Set Size: {len(y_test):,} movies\n")
        f.write("=" * 72 + "\n\n")
        f.write(report)

    out_pred = pd.DataFrame({
        "id": test_df["id"],
        "title": test_df["title"],
        "actual_genre": y_test,
        "predicted_genre": best_preds,
        "correct": best_preds == y_test,
    })
    if hasattr(best_clf, "predict_proba"):
        out_pred["confidence"] = np.round(best_clf.predict_proba(X_test_vec).max(axis=1), 4)
    out_pred.to_csv(out_dir / "test_predictions.csv", index=False)

    save_plots(train_df, metrics_df, y_test, best_preds, best_name, plots_dir)
    print("Done! All artifacts saved.")


if __name__ == "__main__":
    main()
