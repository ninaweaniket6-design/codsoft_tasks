# Task 4: Spam SMS Detection

Machine learning NLP pipeline that classifies SMS messages as **Spam** or **Legitimate (Ham)** using **TF-IDF feature extraction** (`unigrams + bigrams`, `sublinear_tf=True`, plus structural normalization tokens for URLs, phone numbers/shortcodes, and currency) across **Support Vector Machines (Linear SVM)**, **Logistic Regression**, and **Multinomial Naive Bayes**.

## Dataset & Data Engineering Highlights

* **Source:** Kaggle / UCI SMS Spam Collection (`spam.csv`)
* **Raw Records:** `5,572` rows (`latin-1` encoded)
* **Data Cleaning:**
  * Repaired **50 rows** where unescaped commas spilled message text into `Unnamed: 2`, `Unnamed: 3`, and `Unnamed: 4` columns instead of truncating them.
  * Removed **414 exact duplicate messages** prior to train/test splitting to prevent data leakage and overly optimistic evaluation metrics.
* **Clean Unique Dataset:** `5,158` unique SMS messages — `4,516` Legitimate (`87.55%`) vs `642` Spam (`12.45%`)
* **Key EDA Signals:**
  * **Message Length:** Spam averages **137.9 characters** (23.7 words) vs **71.0 characters** (14.2 words) for legitimate SMS.
  * **Numbers & Shortcodes:** **86.6%** of spam contains 4+ digits (avg **15.4 digits/SMS**) vs just **1.6%** of ham (avg **0.3 digits/SMS**).
  * **URLs / Shortcodes:** Present in **79.3%** of spam vs **0.3%** of ham.

![SMS Spam EDA](plots/spam_eda.png)

## Model Benchmark Results (20% Stratified Test Set, n = 1,032 Unique SMS)

| Model | Accuracy | Precision (Spam) | Recall (Spam) | F1 (Spam) | ROC-AUC | PR-AUC | 5-Fold CV F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear SVM (Calibrated)** | **99.03%** | 96.83% | **95.31%** | **96.06%** | 0.9981 | 0.9910 | 0.9482 |
| Linear SVM (Balanced) | 98.93% | 96.06% | **95.31%** | 95.69% | 0.9980 | 0.9904 | 0.9492 |
| Logistic Regression (Balanced) | 98.93% | 96.06% | **95.31%** | 95.69% | 0.9982 | 0.9894 | 0.9489 |
| Multinomial Naive Bayes (`alpha=0.1`) | 98.64% | 98.31% | 90.62% | 94.31% | 0.9919 | 0.9756 | **0.9555** |
| Logistic Regression (`C=5.0`) | 98.64% | 99.14% | 89.84% | 94.26% | **0.9985** | **0.9911** | 0.9329 |
| Multinomial Naive Bayes (`alpha=1.0`) | 97.58% | **100.00%** | 80.47% | 89.18% | 0.9843 | 0.9615 | 0.8585 |

* **Best Overall Model:** **Calibrated Linear SVM** achieved **99.03% accuracy** and **96.06% Spam F1**, making only **4 false positives** out of 904 legitimate messages (`99.56%` specificity) and catching **122 of 128** spam messages (`95.31%` recall).

![Model Comparison](plots/model_comparison.png)

![ROC and PR Curves](plots/roc_pr_curves.png)

![Confusion Matrix and Top Spam Indicators](plots/confusion_matrix_and_top_terms.png)

## Project Structure

```text
Task_4_Spam_SMS_Detection/
├── app.py                                # Interactive Streamlit SMS Spam Detector
├── spam_sms_detection.ipynb              # Full executed EDA, benchmarking & evaluation notebook
├── requirements.txt                      # Python dependencies
├── .gitignore
├── src/
│   ├── preprocess.py                     # CSV loader, comma-spill repair, deduplication & SMS cleaner
│   ├── train.py                          # 5-fold CV, 6-model benchmark, export & dark-themed charts
│   └── predict.py                        # CLI inference script
├── models/
│   └── spam_model.joblib                 # Pre-trained TF-IDF + Calibrated Linear SVM (~362 KB)
├── outputs/
│   ├── model_comparison.csv              # Full benchmark metrics table
│   ├── classification_report.txt         # Precision/recall/F1 report for best model
│   ├── top_spam_features.csv             # Top weighted TF-IDF spam & ham indicator terms
│   └── test_predictions.csv              # All 1,032 test predictions ranked by spam probability
└── plots/
    ├── spam_eda.png
    ├── model_comparison.png
    ├── roc_pr_curves.png
    └── confusion_matrix_and_top_terms.png
```

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run instant CLI prediction (uses pre-trained model)
```bash
python src/predict.py --message "URGENT! You have won a £2,000 prize! Text CLAIM to 87121 now."
```

### 3. Launch interactive Streamlit demo
```bash
python -m streamlit run app.py
```

### 4. Retrain from scratch
Place `spam.csv` inside a `data/` folder, then run:
```bash
python src/train.py --data data/spam.csv
```
