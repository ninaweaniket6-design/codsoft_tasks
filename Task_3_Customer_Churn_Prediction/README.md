# Task 3: Customer Churn Prediction

Machine learning pipeline that predicts bank customer churn across **10,000 customer records** using demographics and account behavior features, benchmarking **Logistic Regression**, **Random Forest**, and **Gradient Boosting**.

## Dataset & Key Exploratory Insights

* **Source:** Kaggle Bank Customer Churn Dataset (`Churn_Modelling.csv`)
* **Size:** `10,000` customers | `10` predictive features (after dropping `RowNumber`, `CustomerId`, `Surname`) | `0` missing values
* **Class Distribution:** `7,963` Retained (`79.63%`) vs `2,037` Churned (`20.37%`)
* **Top Churn Drivers Discovered in EDA:**
  * **Age:** Churned customers average **44.8 years** vs **37.4 years** for retained customers.
  * **Number of Products:** Customers with **2 products** have the lowest churn (**7.6%**), while customers with **3 or 4 products** churn at **82.7%** and **100.0%** respectively.
  * **Geography:** **Germany** shows roughly **2× the churn rate** (**32.4%**) compared to France (**16.2%**) and Spain (**16.7%**).
  * **Activity Status:** Inactive members churn at **26.9%** vs **14.3%** for active members.

![Exploratory Analysis](plots/churn_eda.png)

## Model Benchmark Results (20% Stratified Test Set, n = 2,000)

| Model | Accuracy | Precision (Churn) | Recall (Churn) | F1 (Churn) | ROC-AUC | PR-AUC | 5-Fold CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting** | **87.15%** | 79.76% | 49.39% | 61.00% | **0.8706** | **0.7264** | **0.8637** |
| Random Forest (Balanced) | 83.55% | 58.19% | 68.06% | **62.74%** | 0.8653 | 0.7020 | 0.8599 |
| Random Forest | 87.00% | **81.82%** | 46.44% | 59.25% | 0.8630 | 0.7065 | 0.8588 |
| Logistic Regression (Balanced) | 71.40% | 38.78% | **70.02%** | 49.91% | 0.7772 | 0.4679 | 0.7662 |
| Logistic Regression | 80.80% | 58.91% | 18.67% | 28.36% | 0.7748 | 0.4790 | 0.7628 |

* **Best Overall Model:** **Gradient Boosting** led on **Accuracy (87.15%)**, **ROC-AUC (0.8706)**, **PR-AUC (0.7264)**, and **5-Fold CV ROC-AUC (0.8637)**.
* **Threshold Tuning for Retention Campaigns:** Lowering Gradient Boosting's probability threshold from `0.50` to the F1-optimal **`0.34`** lifts churn Recall from **49.4% → 62.4%** and churn F1 from **61.0% → 64.1%** (at **85.8%** accuracy).

![Model Comparison](plots/model_comparison.png)

![ROC and PR Curves](plots/roc_pr_curves.png)

![Confusion Matrix and Feature Importance](plots/confusion_matrix_and_importance.png)

## Project Structure

```text
Task_3_Customer_Churn_Prediction/
├── app.py                              # Interactive Streamlit churn risk predictor
├── customer_churn_prediction.ipynb     # Full executed EDA, benchmarking & evaluation notebook
├── requirements.txt                    # Python dependencies
├── .gitignore
├── src/
│   ├── preprocess.py                   # Data loader & scikit-learn ColumnTransformer
│   ├── train.py                        # 5-fold CV, benchmarking, model export & plotting
│   └── predict.py                      # CLI single-customer inference script
├── models/
│   └── churn_model.joblib              # Pre-trained Gradient Boosting pipeline (~202 KB)
├── outputs/
│   ├── model_comparison.csv            # Full benchmark metrics table
│   ├── classification_report.txt       # Default (0.50) & F1-tuned (0.34) reports
│   ├── feature_importances.csv         # Gradient Boosting feature importances
│   └── test_predictions.csv            # All 2,000 test predictions with probabilities & risk tiers
└── plots/
    ├── churn_eda.png
    ├── model_comparison.png
    ├── roc_pr_curves.png
    └── confusion_matrix_and_importance.png
```

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run instant CLI prediction (uses pre-trained model)
```bash
python src/predict.py --geography Germany --gender Female --age 52 --balance 135000 --products 3 --active 0
```

### 3. Launch interactive Streamlit demo
```bash
python -m streamlit run app.py
```

### 4. Retrain from scratch
Place `Churn_Modelling.csv` inside a `data/` folder, then run:
```bash
python src/train.py --data data/Churn_Modelling.csv
```
