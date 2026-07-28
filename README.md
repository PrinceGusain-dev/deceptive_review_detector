# 🕵️‍♂️ Deceptive Review Detector

[![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-purple.svg)](https://pandas.pydata.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

An end-to-end Machine Learning pipeline and interactive CLI application that identifies deceptive, computer-generated, or fake reviews. The system is trained on an integrated, multi-domain dataset spanning **hotels and consumer products** to generalize effectively across different writing styles and platforms.

---

## 🚀 Project Overview

Online reviews are a primary driver of consumer decisions. Unfortunately, they are frequently manipulated by automated bots or paid actors writing fake reviews. This project addresses the challenge by extracting text-based and meta-linguistic features, comparing multiple classification models, and serving the highest-performing model through an interactive prediction CLI with confidence probability scores.

### 🌟 Key Features
- **Multi-Domain Training**: Integrates distinct datasets for superior generalization:
  - **Hotel Reviews**: Deceptive Opinion Spam Corpus (truthful vs. deceptive).
  - **Product Reviews**: Amazon fake reviews dataset (Computer-Generated `CG` vs. Original `OR`).
- **Linguistic Feature Engineering**: Extracts textual metrics beyond TF-IDF:
  - *Review Length*: Word count of the review.
  - *Punctuation Density*: Frequency of punctuation marks.
  - *Promotional Language*: Counts of highly positive/sales-oriented buzzwords.
  - *Capitalization Ratio*: Counts of words in ALL CAPS (indicative of shouty/spammy text).
- **Comprehensive Model Selection**: Evaluates machine learning architectures using validation and test datasets.
- **Interactive Prediction Tool**: A user-friendly CLI to check any review text instantly using the pre-trained production pipeline, outputting a prediction and corresponding confidence score.

---

## 📊 Model Evaluation & Comparison

Various machine learning algorithms were trained and optimized on the combined dataset. Below is a summary of the performance metrics across validation and test sets:

| Model Architecture | Val Accuracy | Test Accuracy | Precision (Test) | Recall (Test) | F1-Score (Test) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Support Vector Classifier (LinearSVC)** 🏆 | **89.82%** | **89.77%** | **0.9081** | **0.8850** | **0.8964** |
| Support Vector Classifier (RBF Kernel) | 87.09% | 86.78% | 0.8824 | 0.8496 | 0.8657 |
| Logistic Regression | 87.56% | 87.39% | 0.8841 | 0.8601 | 0.8719 |
| XGBoost Classifier | 82.29% | 83.85% | 0.8354 | 0.8427 | 0.8390 |
| Random Forest Classifier | 80.10% | 79.30% | 0.7712 | 0.8340 | 0.8014 |

*Note: **LinearSVC** (with hyperparameter $C=1.0$ and max iterations set to 100) achieved the highest overall accuracy and balanced F1-score. This model has been saved as the production classifier.*

---

## 📁 Repository Structure

```directory
├── data/                    # (Local only / gitignored) Raw CSV files from datasets
├── model/                   # Serialized production pipeline models
│   ├── model.pkl            # Trained LinearSVC model
│   └── preprocessor.pkl     # Pre-trained ColumnTransformer pipeline (TF-IDF + Scaler)
├── notebooks/               # Jupyter Notebooks containing EDA and Model Development
│   ├── combined_data.ipynb  # Merging and pre-processing separate corpora
│   ├── hotel_data_eda.ipynb # Exploratory data analysis for hotel reviews
│   ├── product_data_eda.ipynb # Exploratory data analysis for Amazon product reviews
│   ├── model_comparison.ipynb # Benchmarking multiple ML algorithms
│   └── final_model_evaluation.ipynb # Detailed performance evaluation of the production LinearSVC model
├── src/                     # Production source code
│   ├── prediction.py        # CLI interface for running predictions (with confidence scores)
│   └── train.py             # Script to fit the preprocessor and model on raw data
├── .gitignore               # Excludes python cache, environments, and raw data
└── README.md                # Project documentation
```

---

## 🛠️ Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/Deceptive_Review_Detector.git
cd Deceptive_Review_Detector
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
This project requires `pandas`, `scikit-learn`, `joblib`, and `numpy`. Install them directly via pip:
```bash
pip install pandas scikit-learn joblib numpy
```

---

## 💻 Usage

### Run Prediction (Inference CLI)
You can test the pre-trained production model instantly. Run the prediction script and input any review when prompted:

```bash
python src/prediction.py
```

**Example Run:**
```text
ENTER THE REVIEW: "I stayed at this hotel last week. The room was spacious and clean, but the service at the front desk was a bit slow. Overall, a decent stay."
THE REVIEW IS GENUINE!!! (Confidence: 89.24%)
do you want to enter more: y

ENTER THE REVIEW: "AMAZING!!! Best product ever!! Guaranteed to make you look 10 years younger overnight!!! Buy it now!!!"
THE REVIEW IS FAKE!!! (Confidence: 99.81%)
```

### Train the Model
If you have the dataset placed in `data/combined_data.csv`, you can retrain the model and export the updated preprocessor and model pickles by running:

```bash
python src/train.py
```

---

## 📈 Feature Engineering Details

The pipeline uses a `ColumnTransformer` that processes features in two parallel paths:
1. **Text Features**: A `TfidfVectorizer` that removes English stop words and extracts unigrams and bigrams (`ngram_range=(1,2)`) from the raw review text.
2. **Numeric Meta-Features**: A `StandardScaler` applied to engineered metrics:
   - **Review Length**: Spam reviews often have excessively short or suspiciously uniform lengths.
   - **Punctuation Count**: Automated/manipulated reviews sometimes exhibit repetitive exclamation marks (`!`) or unusual symbol frequencies.
   - **Promotional Words**: Counts occurrences of marketing/hype words like *amazing*, *best*, *guaranteed*, *buy*, *worth*, etc.
   - **Capitalization Count**: Captures uppercase words typically used in clickbait or high-pressure spam reviews.
