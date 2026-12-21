# Task 1: Movie Genre Classification

Machine learning pipeline that predicts a movie's genre across **27 IMDb genres** from its title and plot summary using **TF-IDF feature extraction** (`unigrams + bigrams`, 30,000 features) and supervised classifiers (**Multinomial Naive Bayes**, **Logistic Regression**, and **Linear SVM**).

## Dataset

* **Source:** Kaggle IMDb Genre Classification Dataset (`train_data.txt`, `test_data.txt`, `test_data_solution.txt`)
* **Format:** `ID ::: TITLE ::: GENRE ::: DESCRIPTION`
* **Size:** `54,214` training movies | `54,200` official test movies | `27` unique genres
* **Key Challenge:** Severe class imbalance — `drama` (25.1%) and `documentary` (24.2%) represent nearly half the dataset, while minority genres like `war` (0.24%) and `news` (0.33%) have fewer than 200 training samples.

![Genre Distribution](plots/genre_distribution.png)

## Model Benchmark Results (Official Test Set, n = 54,200)

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1 | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (`C=3.0`, SAGA)** | **60.67%** | **59.16%** | **60.67%** | **57.57%** | 35.02% |
| Linear SVM (`C=0.35`) | 60.54% | 58.09% | 60.54% | 57.17% | 34.89% |
| Multinomial Naive Bayes (`alpha=0.1`) | 57.37% | 56.54% | 57.37% | 52.00% | 27.07% |
| Linear SVM (`C=0.25`, `class_weight="balanced"`) | 54.61% | 60.02% | 54.61% | 56.01% | **37.99%** |

* **Best Overall Model:** **Logistic Regression** achieved the highest test accuracy (**60.67%**) and Weighted F1 (**57.57%**) while outputting calibrated genre probabilities for top-K predictions.
* **Best Minority-Genre Recall:** **Balanced Linear SVM** lifted Macro F1 to **37.99%** (+3.0 points) by penalizing errors on rare genres more heavily.

![Model Comparison](plots/model_comparison.png)

![Confusion Matrix](plots/confusion_matrix.png)

## Project Structure

```text
Task_1_Movie_Genre_Classification/
├── app.py                              # Interactive Streamlit web demo
├── movie_genre_classification.ipynb    # Full EDA, training & evaluation notebook
├── requirements.txt                    # Python dependencies
├── .gitignore
├── src/
│   ├── preprocess.py                   # `:::` dataset loader & text normalizer
│   ├── train.py                        # End-to-end training, benchmarking & plotting
│   └── predict.py                      # CLI inference script
├── models/
│   └── movie_genre_model.joblib        # Pre-trained TF-IDF + Logistic Regression pipeline
├── outputs/
│   ├── model_comparison.csv            # Benchmark summary table
│   ├── classification_report.txt       # Per-genre precision/recall/F1 across all 27 genres
│   └── test_predictions_sample.csv     # First 1,000 test set predictions vs ground truth
└── plots/
    ├── genre_distribution.png
    ├── model_comparison.png
    └── confusion_matrix.png
```

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run instant CLI prediction (uses pre-trained model)
```bash
python src/predict.py --title "Interstellar Voyage" --plot "A crew of astronauts travels through a wormhole in deep space searching for a habitable planet."
```

### 3. Launch interactive Streamlit demo
```bash
streamlit run app.py
```

### 4. Retrain from scratch
Place `train_data.txt`, `test_data.txt`, and `test_data_solution.txt` inside a `data/` folder, then run:
```bash
python src/train.py --data-dir data
```
