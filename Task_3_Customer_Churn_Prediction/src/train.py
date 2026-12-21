"""End-to-end training, benchmarking, and artifact generation for Task 3: Customer Churn Prediction."""

import argparse
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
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
from sklearn.pipeline import Pipeline

from preprocess import CAT_COLS, FEATURE_COLS, NUM_COLS, TARGET_COL, build_preprocessor, load_churn_dataset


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
    feat_imp_df: pd.DataFrame,
    plots_dir: Path,
) -> None:
    configure_dark_plot_style()
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. 2x2 EDA Dashboard
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), dpi=160)
    overall_churn = df[TARGET_COL].mean() * 100
    fig.suptitle(f"Customer Churn Exploratory Analysis (n = {len(df):,} | Overall Churn = {overall_churn:.1f}%)", fontsize=14, fontweight="bold", y=0.98)

    geo_churn = df.groupby("Geography")[TARGET_COL].mean() * 100
    bars = axes[0, 0].bar(geo_churn.index, geo_churn.values, color=["#388BFD", "#F85149", "#388BFD"], width=0.55)
    axes[0, 0].set_title("Churn Rate by Geography", fontsize=11.5, fontweight="bold")
    axes[0, 0].set_ylabel("Churn Rate (%)")
    axes[0, 0].set_ylim(0, 42)
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.45)
    axes[0, 0].set_axisbelow(True)
    for b in bars:
        axes[0, 0].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", fontsize=9.5, fontweight="bold")

    prod_churn = df.groupby("NumOfProducts")[TARGET_COL].mean() * 100
    bars = axes[0, 1].bar(prod_churn.index.astype(str), prod_churn.values, color=["#D29922", "#3FB950", "#F85149", "#DA3633"], width=0.55)
    axes[0, 1].set_title("Churn Rate by Number of Products", fontsize=11.5, fontweight="bold")
    axes[0, 1].set_xlabel("Number of Products")
    axes[0, 1].set_ylabel("Churn Rate (%)")
    axes[0, 1].set_ylim(0, 115)
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[0, 1].set_axisbelow(True)
    for b in bars:
        axes[0, 1].text(b.get_x() + b.get_width() / 2, b.get_height() + 2.5, f"{b.get_height():.1f}%", ha="center", fontsize=9.5, fontweight="bold")

    axes[1, 0].hist(df[df[TARGET_COL] == 0]["Age"], bins=25, alpha=0.65, label=f"Retained (mean {df[df[TARGET_COL] == 0]['Age'].mean():.1f})", color="#388BFD", density=True)
    axes[1, 0].hist(df[df[TARGET_COL] == 1]["Age"], bins=25, alpha=0.65, label=f"Churned (mean {df[df[TARGET_COL] == 1]['Age'].mean():.1f})", color="#F85149", density=True)
    axes[1, 0].set_title("Age Distribution: Retained vs Churned", fontsize=11.5, fontweight="bold")
    axes[1, 0].set_xlabel("Age (years)")
    axes[1, 0].set_ylabel("Density")
    axes[1, 0].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1, 0].legend(facecolor="#0F1117", edgecolor="#30363D", fontsize=9)

    seg_df = df.groupby(["Gender", "IsActiveMember"])[TARGET_COL].mean().unstack() * 100
    seg_df.columns = ["Inactive", "Active"]
    x = np.arange(len(seg_df.index))
    w = 0.34
    b1 = axes[1, 1].bar(x - w / 2, seg_df["Inactive"], w, label="Inactive Member", color="#F85149")
    b2 = axes[1, 1].bar(x + w / 2, seg_df["Active"], w, label="Active Member", color="#3FB950")
    axes[1, 1].set_title("Churn Rate by Gender & Activity Status", fontsize=11.5, fontweight="bold")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(seg_df.index)
    axes[1, 1].set_ylabel("Churn Rate (%)")
    axes[1, 1].set_ylim(0, 40)
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1, 1].set_axisbelow(True)
    axes[1, 1].legend(facecolor="#0F1117", edgecolor="#30363D", fontsize=9)
    for grp in (b1, b2):
        for b in grp:
            axes[1, 1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.9, f"{b.get_height():.1f}%", ha="center", fontsize=9)

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(plots_dir / "churn_eda.png", dpi=160)
    plt.close()

    # 2. Model Comparison
    fig, ax = plt.subplots(figsize=(11, 5.8), dpi=160)
    x = np.arange(len(metrics_df))
    width = 0.25
    b1 = ax.bar(x - width, metrics_df["Accuracy"] * 100, width, label="Accuracy (%)", color="#388BFD")
    b2 = ax.bar(x, metrics_df["ROC-AUC"] * 100, width, label="ROC-AUC (%)", color="#3FB950")
    b3 = ax.bar(x + width, metrics_df["F1 (Churn)"] * 100, width, label="Churn F1 (%)", color="#D29922")
    ax.set_title(f"Classifier Benchmark on Stratified Test Set (n = {len(y_test):,})", fontsize=14, fontweight="bold", pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df["Model"], fontsize=9.5, rotation=10, ha="right")
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_ylim(0, 102)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="#0F1117", edgecolor="#30363D", fontsize=10)
    for grp in (b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#E6EDF3")
    plt.tight_layout()
    plt.savefig(plots_dir / "model_comparison.png", dpi=160)
    plt.close()

    # 3. ROC & Precision-Recall Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), dpi=160)
    palette = ["#3FB950", "#388BFD", "#A371F7", "#D29922", "#F85149"]
    for (name, probs), color in zip(probs_by_model.items(), palette):
        fpr, tpr, _ = roc_curve(y_test, probs)
        ax1.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, probs):.3f})", linewidth=2.0, color=color)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ax2.plot(rec, prec, label=f"{name} (AP = {average_precision_score(y_test, probs):.3f})", linewidth=2.0, color=color)

    ax1.plot([0, 1], [0, 1], "--", color="#6E7681", linewidth=1.2, label="Random Baseline")
    ax1.set_title("ROC Curves (All Models)", fontsize=12.5, fontweight="bold")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate (Recall)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(facecolor="#0F1117", edgecolor="#30363D", fontsize=8.5, loc="lower right")

    ax2.axhline(y_test.mean(), linestyle="--", color="#6E7681", linewidth=1.2, label=f"No-Skill ({y_test.mean():.2f})")
    ax2.set_title("Precision-Recall Curves (Churn Class)", fontsize=12.5, fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(facecolor="#0F1117", edgecolor="#30363D", fontsize=8.5, loc="upper right")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(plots_dir / "roc_pr_curves.png", dpi=160)
    plt.close()

    # 4. Confusion Matrix & Feature Importance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=160)
    cm = confusion_matrix(y_test, best_preds)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Retained", "Predicted Churned"],
        yticklabels=["Actual Retained", "Actual Churned"],
        linewidths=0.6,
        linecolor="#0F1117",
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax1,
    )
    ax1.set_title(f"Confusion Matrix — {best_name} (t = 0.50)", fontsize=12, fontweight="bold", pad=10)

    fi_plot = feat_imp_df.sort_values("Importance", ascending=True)
    colors_fi = ["#3FB950" if i >= len(fi_plot) - 3 else "#388BFD" for i in range(len(fi_plot))]
    bars = ax2.barh(fi_plot["Feature"], fi_plot["Importance"] * 100, color=colors_fi, height=0.7)
    ax2.set_title(f"Feature Importance — {best_name}", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Relative Importance (%)")
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for b in bars:
        w = b.get_width()
        ax2.text(w + 0.6, b.get_y() + b.get_height() / 2, f"{w:.1f}%", va="center", fontsize=8.5, color="#E6EDF3")
    ax2.set_xlim(0, fi_plot["Importance"].max() * 118)
    plt.tight_layout()
    plt.savefig(plots_dir / "confusion_matrix_and_importance.png", dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark Customer Churn Prediction models.")
    parser.add_argument("--data", type=str, default="data/Churn_Modelling.csv", help="Path to Churn_Modelling.csv")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for evaluation outputs")
    parser.add_argument("--model-dir", type=str, default="models", help="Directory for saved model pipeline")
    parser.add_argument("--plots-dir", type=str, default="plots", help="Directory for charts")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    plots_dir = Path(args.plots_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading dataset...")
    df = load_churn_dataset(args.data)
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].values
    X_train, X_test, y_train, y_test, _, idx_test = train_test_split(
        X, y, df.index, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Total: {len(df):,} | Train: {len(X_train):,} | Test: {len(X_test):,} | Churn Rate: {y.mean()*100:.2f}%")

    model_specs = {
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, subsample=0.8, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1),
        "Random Forest (Balanced)": RandomForestClassifier(n_estimators=300, max_depth=10, min_samples_leaf=4, class_weight="balanced", random_state=42, n_jobs=-1),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Logistic Regression (Balanced)": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    }

    print("[2/4] Running 5-fold cross-validation & test evaluation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    trained_pipes = {}
    probs_by_model = {}
    preds_by_model = {}

    for name, clf in model_specs.items():
        t0 = time.time()
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", clf)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean()
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        elapsed = time.time() - t0

        rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, preds), 4),
            "Precision (Churn)": round(precision_score(y_test, preds, zero_division=0), 4),
            "Recall (Churn)": round(recall_score(y_test, preds, zero_division=0), 4),
            "F1 (Churn)": round(f1_score(y_test, preds, zero_division=0), 4),
            "ROC-AUC": round(roc_auc_score(y_test, probs), 4),
            "PR-AUC": round(average_precision_score(y_test, probs), 4),
            "5-Fold CV ROC-AUC": round(cv_auc, 4),
            "Time (s)": round(elapsed, 2),
        })
        trained_pipes[name] = pipe
        probs_by_model[name] = probs
        preds_by_model[name] = preds
        print(f"      {name:32s} | Acc: {rows[-1]['Accuracy']:.4f} | ROC-AUC: {rows[-1]['ROC-AUC']:.4f} | F1: {rows[-1]['F1 (Churn)']:.4f}")

    metrics_df = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    metrics_df.to_csv(out_dir / "model_comparison.csv", index=False)

    best_name = metrics_df.loc[0, "Model"]
    best_pipe = trained_pipes[best_name]
    best_probs = probs_by_model[best_name]
    best_preds = preds_by_model[best_name]

    prec_arr, rec_arr, thresh_arr = precision_recall_curve(y_test, best_probs)
    f1_arr = 2 * prec_arr[:-1] * rec_arr[:-1] / np.clip(prec_arr[:-1] + rec_arr[:-1], 1e-9, None)
    best_thresh = float(thresh_arr[int(np.argmax(f1_arr))])
    best_preds_tuned = (best_probs >= best_thresh).astype(int)

    print(f"[3/4] Saving best model ({best_name}), reports, and test predictions...")
    joblib.dump(best_pipe, model_dir / "churn_model.joblib", compress=6)

    with open(out_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Best Model: {best_name}\n")
        f.write(f"Test Set Size: {len(y_test):,} customers (20% stratified split)\n")
        f.write(f"ROC-AUC: {roc_auc_score(y_test, best_probs):.4f} | PR-AUC: {average_precision_score(y_test, best_probs):.4f}\n")
        f.write("=" * 72 + "\n\n")
        f.write("--- Default Threshold (0.50) ---\n")
        f.write(classification_report(y_test, best_preds, target_names=["Retained (0)", "Churned (1)"], digits=4) + "\n")
        f.write(f"--- F1-Optimal Threshold ({best_thresh:.2f}) ---\n")
        f.write(classification_report(y_test, best_preds_tuned, target_names=["Retained (0)", "Churned (1)"], digits=4))

    ohe_names = best_pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(CAT_COLS).tolist()
    feat_imp_df = pd.DataFrame({
        "Feature": NUM_COLS + ohe_names,
        "Importance": best_pipe.named_steps["clf"].feature_importances_,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)
    feat_imp_df.to_csv(out_dir / "feature_importances.csv", index=False)

    pred_df = df.loc[idx_test, ["CustomerId", "Surname", "Geography", "Gender", "Age", "Balance", "NumOfProducts", "IsActiveMember"]].copy()
    pred_df["Actual_Exited"] = y_test
    pred_df["Predicted_Exited"] = best_preds
    pred_df["Churn_Probability"] = np.round(best_probs, 4)
    pred_df["Risk_Tier"] = pd.cut(best_probs, bins=[-0.01, 0.25, 0.50, 0.75, 1.01], labels=["Low", "Moderate", "High", "Critical"])
    pred_df["Correct"] = pred_df["Actual_Exited"] == pred_df["Predicted_Exited"]
    pred_df.sort_values("Churn_Probability", ascending=False).to_csv(out_dir / "test_predictions.csv", index=False)

    print("[4/4] Generating evaluation plots...")
    save_plots(df, metrics_df, y_test, probs_by_model, best_name, best_preds, feat_imp_df, plots_dir)
    print("Done! All artifacts saved.")


if __name__ == "__main__":
    main()
