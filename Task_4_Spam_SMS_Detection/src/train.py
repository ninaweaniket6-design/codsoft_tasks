"""End-to-end training, benchmarking, and artifact generation for Task 4: Spam SMS Detection."""

import argparse
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from preprocess import load_sms_dataset, preprocess_sms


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
    df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    y_test: np.ndarray,
    probs_by_model: dict,
    best_name: str,
    best_preds: np.ndarray,
    top_terms_df: pd.DataFrame,
    plots_dir: Path,
) -> None:
    configure_dark_plot_style()
    plots_dir.mkdir(parents=True, exist_ok=True)

    df = df.copy()
    df["char_len"] = df["message"].str.len()
    df["word_count"] = df["message"].str.split().str.len()
    df["digit_count"] = df["message"].apply(lambda s: sum(ch.isdigit() for ch in s))
    df["has_currency_or_promo"] = df["message"].str.contains(r"[$£€]|\bfree\b|\bwin\b|\bprize\b|\bclaim\b|\bcash\b", case=False, regex=True).astype(int)
    df["has_url_or_phone"] = df["message"].str.contains(r"http|www\.|\.com|\b\d{5,}\b", case=False, regex=True).astype(int)

    # 1. 2x2 EDA Dashboard
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), dpi=160)
    fig.suptitle(f"SMS Spam Exploratory Analysis (n = {len(df):,} Unique Messages | Spam = {df['target'].mean()*100:.1f}%)", fontsize=14, fontweight="bold", y=0.98)

    counts = df["label"].value_counts()
    bars = axes[0, 0].bar(["Legitimate (Ham)", "Spam"], [counts["ham"], counts["spam"]], color=["#3FB950", "#F85149"], width=0.52)
    axes[0, 0].set_title("Class Distribution (Deduplicated Dataset)", fontsize=11.5, fontweight="bold")
    axes[0, 0].set_ylabel("Number of Messages")
    axes[0, 0].set_ylim(0, counts.max() * 1.18)
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.45)
    axes[0, 0].set_axisbelow(True)
    for b in bars:
        h = b.get_height()
        axes[0, 0].text(b.get_x() + b.get_width() / 2, h + 100, f"{int(h):,} ({100*h/len(df):.1f}%)", ha="center", fontsize=9.5, fontweight="bold")

    axes[0, 1].hist(df[df["target"] == 0]["char_len"].clip(upper=300), bins=30, alpha=0.65, color="#388BFD", label=f"Ham (mean {df[df['target']==0]['char_len'].mean():.0f} chars)", density=True)
    axes[0, 1].hist(df[df["target"] == 1]["char_len"].clip(upper=300), bins=30, alpha=0.65, color="#F85149", label=f"Spam (mean {df[df['target']==1]['char_len'].mean():.0f} chars)", density=True)
    axes[0, 1].set_title("Message Length Distribution (Clipped at 300 chars)", fontsize=11.5, fontweight="bold")
    axes[0, 1].set_xlabel("Character Length")
    axes[0, 1].set_ylabel("Density")
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[0, 1].legend(facecolor="#0F1117", edgecolor="#30363D", fontsize=9)

    sig_stats = pd.DataFrame({
        "Ham (%)": [
            (df[df["target"] == 0]["digit_count"] >= 4).mean() * 100,
            df[df["target"] == 0]["has_url_or_phone"].mean() * 100,
            df[df["target"] == 0]["has_currency_or_promo"].mean() * 100,
        ],
        "Spam (%)": [
            (df[df["target"] == 1]["digit_count"] >= 4).mean() * 100,
            df[df["target"] == 1]["has_url_or_phone"].mean() * 100,
            df[df["target"] == 1]["has_currency_or_promo"].mean() * 100,
        ],
    }, index=["4+ Digits", "URL / Shortcode", "Currency / Promo"])
    x = np.arange(len(sig_stats))
    w = 0.34
    b1 = axes[1, 0].bar(x - w / 2, sig_stats["Ham (%)"], w, label="Ham", color="#3FB950")
    b2 = axes[1, 0].bar(x + w / 2, sig_stats["Spam (%)"], w, label="Spam", color="#F85149")
    axes[1, 0].set_title("Key Structural Signals: Ham vs Spam", fontsize=11.5, fontweight="bold")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(sig_stats.index)
    axes[1, 0].set_ylabel("Messages Containing Signal (%)")
    axes[1, 0].set_ylim(0, 108)
    axes[1, 0].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1, 0].set_axisbelow(True)
    axes[1, 0].legend(facecolor="#0F1117", edgecolor="#30363D", fontsize=9)
    for grp in (b1, b2):
        for b in grp:
            axes[1, 0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.1f}%", ha="center", fontsize=8.5)

    means_df = pd.DataFrame({
        "Ham": [df[df["target"] == 0]["word_count"].mean(), df[df["target"] == 0]["digit_count"].mean()],
        "Spam": [df[df["target"] == 1]["word_count"].mean(), df[df["target"] == 1]["digit_count"].mean()],
    }, index=["Avg Words / SMS", "Avg Digits / SMS"])
    x2 = np.arange(len(means_df))
    b1 = axes[1, 1].bar(x2 - w / 2, means_df["Ham"], w, label="Ham", color="#388BFD")
    b2 = axes[1, 1].bar(x2 + w / 2, means_df["Spam"], w, label="Spam", color="#D29922")
    axes[1, 1].set_title("Average Words & Digits per Message", fontsize=11.5, fontweight="bold")
    axes[1, 1].set_xticks(x2)
    axes[1, 1].set_xticklabels(means_df.index)
    axes[1, 1].set_ylabel("Average Count")
    axes[1, 1].set_ylim(0, 30)
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1, 1].set_axisbelow(True)
    axes[1, 1].legend(facecolor="#0F1117", edgecolor="#30363D", fontsize=9)
    for grp in (b1, b2):
        for b in grp:
            axes[1, 1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.1f}", ha="center", fontsize=9)

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(plots_dir / "spam_eda.png", dpi=160)
    plt.close()

    # 2. Model Comparison
    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=160)
    x = np.arange(len(metrics_df))
    width = 0.25
    b1 = ax.bar(x - width, metrics_df["Accuracy"] * 100, width, label="Accuracy (%)", color="#388BFD")
    b2 = ax.bar(x, metrics_df["F1 (Spam)"] * 100, width, label="Spam F1 (%)", color="#3FB950")
    b3 = ax.bar(x + width, metrics_df["Recall (Spam)"] * 100, width, label="Spam Recall (%)", color="#D29922")
    ax.set_title(f"Classifier Benchmark on Stratified Test Set (n = {len(y_test):,} Unique SMS)", fontsize=14, fontweight="bold", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df["Model"], fontsize=9, rotation=12, ha="right")
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_ylim(70, 103)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#0F1117", edgecolor="#30363D", fontsize=10, loc="lower left")
    for grp in (b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, color="#E6EDF3")
    plt.tight_layout()
    plt.savefig(plots_dir / "model_comparison.png", dpi=160)
    plt.close()

    # 3. ROC & Precision-Recall Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), dpi=160)
    palette = ["#3FB950", "#388BFD", "#A371F7", "#D29922", "#F85149", "#79C0FF"]
    for (name, probs), color in zip(probs_by_model.items(), palette):
        fpr, tpr, _ = roc_curve(y_test, probs)
        ax1.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, probs):.4f})", linewidth=2.0, color=color)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ax2.plot(rec, prec, label=f"{name} (AP = {average_precision_score(y_test, probs):.4f})", linewidth=2.0, color=color)

    ax1.plot([0, 1], [0, 1], "--", color="#6E7681", linewidth=1.2)
    ax1.set_title("ROC Curves (All Models)", fontsize=12.5, fontweight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.set_xlim(-0.01, 0.25)
    ax1.set_ylim(0.75, 1.01)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(facecolor="#0F1117", edgecolor="#30363D", fontsize=8, loc="lower right")

    ax2.set_title("Precision-Recall Curves (Spam Class)", fontsize=12.5, fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_xlim(0.4, 1.01)
    ax2.set_ylim(0.5, 1.02)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(facecolor="#0F1117", edgecolor="#30363D", fontsize=8, loc="lower left")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(plots_dir / "roc_pr_curves.png", dpi=160)
    plt.close()

    # 4. Confusion Matrix & Top Spam Terms
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.4), dpi=160)
    cm = confusion_matrix(y_test, best_preds)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Ham", "Predicted Spam"],
        yticklabels=["Actual Ham", "Actual Spam"],
        linewidths=0.6,
        linecolor="#0F1117",
        annot_kws={"size": 14, "weight": "bold"},
        ax=ax1,
    )
    ax1.set_title(f"Confusion Matrix — {best_name}", fontsize=12, fontweight="bold", pad=10)

    top_spam_plot = top_terms_df[top_terms_df["Direction"] == "Spam"].head(12).iloc[::-1]
    bars = ax2.barh(top_spam_plot["Term"], top_spam_plot["Weight"], color="#F85149", height=0.7)
    ax2.set_title("Top 12 TF-IDF Spam Indicator Terms (Linear SVM)", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("SVM Weight (Higher = Stronger Spam Signal)")
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for b in bars:
        w = b.get_width()
        ax2.text(w + 0.05, b.get_y() + b.get_height() / 2, f"{w:.2f}", va="center", fontsize=8.5, color="#E6EDF3")
    ax2.set_xlim(0, top_spam_plot["Weight"].max() * 1.18)
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrix_and_top_terms.png", dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark SMS Spam Detection classifiers.")
    parser.add_argument("--data", type=str, default="data/spam.csv", help="Path to spam.csv")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for evaluation reports")
    parser.add_argument("--model-dir", type=str, default="models", help="Directory for saved joblib pipeline")
    parser.add_argument("--plots-dir", type=str, default="plots", help="Directory for evaluation charts")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    plots_dir = Path(args.plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading & cleaning dataset...")
    df, dups = load_sms_dataset(args.data, deduplicate=True)
    df["clean_text"] = df["message"].apply(preprocess_sms)
    X = df["clean_text"].values
    y = df["target"].values
    X_train, X_test, y_train, y_test, _, idx_test = train_test_split(
        X, y, df.index, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Removed {dups} exact duplicates | Unique SMS: {len(df):,} | Train: {len(X_train):,} | Test: {len(X_test):,}")

    model_specs = {
        "Linear SVM (Calibrated)": CalibratedClassifierCV(LinearSVC(C=1.0, dual=True, random_state=42), cv=5),
        "Linear SVM (Balanced)": CalibratedClassifierCV(LinearSVC(C=0.8, class_weight="balanced", dual=True, random_state=42), cv=5),
        "Multinomial Naive Bayes (alpha=0.1)": MultinomialNB(alpha=0.1),
        "Multinomial Naive Bayes (alpha=1.0)": MultinomialNB(alpha=1.0),
        "Logistic Regression (C=5.0)": LogisticRegression(C=5.0, max_iter=1000, random_state=42),
        "Logistic Regression (Balanced)": LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=42),
    }

    print("[2/4] Running 5-fold cross-validation & test evaluation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows, trained_pipes, probs_by_model, preds_by_model = [], {}, {}, {}

    for name, clf in model_specs.items():
        t0 = time.time()
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=12000)),
            ("clf", clf),
        ])
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1").mean()
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        elapsed = time.time() - t0

        rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, preds), 4),
            "Precision (Spam)": round(precision_score(y_test, preds, zero_division=0), 4),
            "Recall (Spam)": round(recall_score(y_test, preds, zero_division=0), 4),
            "F1 (Spam)": round(f1_score(y_test, preds, zero_division=0), 4),
            "ROC-AUC": round(roc_auc_score(y_test, probs), 4),
            "PR-AUC": round(average_precision_score(y_test, probs), 4),
            "5-Fold CV F1": round(cv_f1, 4),
            "Time (s)": round(elapsed, 2),
        })
        trained_pipes[name] = pipe
        probs_by_model[name] = probs
        preds_by_model[name] = preds
        print(f"      {name:36s} | Acc: {rows[-1]['Accuracy']:.4f} | F1: {rows[-1]['F1 (Spam)']:.4f} | PR-AUC: {rows[-1]['PR-AUC']:.4f}")

    metrics_df = pd.DataFrame(rows).sort_values(["F1 (Spam)", "PR-AUC"], ascending=False).reset_index(drop=True)
    metrics_df.to_csv(out_dir / "model_comparison.csv", index=False)

    best_name = metrics_df.loc[0, "Model"]
    best_pipe = trained_pipes[best_name]
    best_probs = probs_by_model[best_name]
    best_preds = preds_by_model[best_name]

    print(f"[3/4] Saving best model ({best_name}), reports, and test predictions...")
    if hasattr(best_pipe.named_steps["tfidf"], "stop_words_"):
        best_pipe.named_steps["tfidf"].stop_words_ = None
    joblib.dump(best_pipe, model_dir / "spam_model.joblib", compress=6)

    with open(out_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Best Model: {best_name}\n")
        f.write(f"Test Set Size: {len(y_test):,} unique SMS messages (20% stratified split after removing {dups} duplicates)\n")
        f.write(f"ROC-AUC: {roc_auc_score(y_test, best_probs):.4f} | PR-AUC: {average_precision_score(y_test, best_probs):.4f}\n")
        f.write("=" * 72 + "\n\n")
        f.write(classification_report(y_test, best_preds, target_names=["Legitimate (ham)", "Spam (spam)"], digits=4))

    tfidf_vis = best_pipe.named_steps["tfidf"]
    svm_vis = LinearSVC(C=1.0, dual=True, random_state=42).fit(tfidf_vis.transform(X_train), y_train)
    feature_names = np.array(tfidf_vis.get_feature_names_out())
    coefs = svm_vis.coef_[0]
    top_spam_idx = np.argsort(coefs)[::-1][:15]
    top_ham_idx = np.argsort(coefs)[:10]
    top_terms_df = pd.DataFrame({
        "Term": np.concatenate([feature_names[top_spam_idx], feature_names[top_ham_idx]]),
        "Weight": np.round(np.concatenate([coefs[top_spam_idx], coefs[top_ham_idx]]), 4),
        "Direction": ["Spam"] * len(top_spam_idx) + ["Legitimate (Ham)"] * len(top_ham_idx),
    })
    top_terms_df.to_csv(out_dir / "top_spam_features.csv", index=False)

    pred_df = pd.DataFrame({
        "message": df.loc[idx_test, "message"].values,
        "actual_label": np.where(y_test == 1, "spam", "ham"),
        "predicted_label": np.where(best_preds == 1, "spam", "ham"),
        "spam_probability": np.round(best_probs, 4),
        "risk_level": pd.cut(best_probs, bins=[-0.01, 0.20, 0.50, 0.85, 1.01], labels=["Safe", "Suspicious", "Likely Spam", "High-Confidence Spam"]),
        "correct": y_test == best_preds,
    }).sort_values("spam_probability", ascending=False)
    pred_df.to_csv(out_dir / "test_predictions.csv", index=False)

    print("[4/4] Generating evaluation plots...")
    save_plots(df, metrics_df, y_test, probs_by_model, best_name, best_preds, top_terms_df, plots_dir)
    print("Done! All artifacts saved.")


if __name__ == "__main__":
    main()
