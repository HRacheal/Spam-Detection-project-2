# SMS Spam Classification using Machine Learning

## Overview
This project implements an end-to-end machine learning pipeline to classify SMS messages as either **Spam** or **Ham (legitimate)**. It applies Natural Language Processing (NLP) techniques for text preprocessing and uses a **Multinomial Naive Bayes** classifier for prediction.

The final model achieves **97% overall accuracy**, with a strong emphasis on avoiding false positives in spam detection.

## Problem Statement
Spam messages pose security and privacy risks, including phishing and fraud. An effective spam detection system must accurately identify spam while ensuring legitimate messages are not incorrectly blocked.

## Objective
To build a reliable SMS spam classification model that:
- Accurately detects spam messages
- Minimizes false positives
- Performs well on imbalanced datasets

## Dataset
- **Name:** SMS Spam Collection Dataset
- **Total Messages:** 5,169 unique SMS messages (after de-duplication)
- **Features:** Raw SMS text
- **Labels:** Ham (0), Spam (1)
- **Class Distribution (Test Set):**
  - Ham: 894
  - Spam: 140 (imbalanced dataset)

## Methodology
### 1. Data Cleaning & Preprocessing
The following NLP techniques were applied using `nltk` and `re`:
- Removal of duplicate messages
- Case normalization (lowercasing)
- Removal of punctuation and numeric characters
- Tokenization and Porter stemming
- Stopword removal

### 2. Feature Engineering
- **TF-IDF Vectorization** used to convert cleaned text into numerical features based on term importance across the corpus.

### 3. Model Implementation
- **Algorithm:** Multinomial Naive Bayes
- **Train/Test Split:** 80% training, 20% testing
- Suitable for discrete word-frequency-based features

## Evaluation & Results
The model was evaluated using a classification report on the test set:

| Metric | Ham (0) | Spam (1) |
|------|---------|----------|
| Precision | 96% | 100% |
| Recall | 100% | 76% |
| F1-Score | 98% | 86% |

### Key Insights
- **Zero False Positives:** The model never classified legitimate messages as spam.
- **Spam Recall:** 76% of spam messages were correctly detected.
- The model prioritizes safety, ensuring genuine messages are not blocked.

## Business Value
- Enhances user trust by preventing legitimate messages from being misclassified
- Can be integrated into SMS filtering systems or messaging platforms
- Demonstrates practical NLP and classification skills applicable to cybersecurity and fintech use cases

## Usage
### Prerequisites
- Python 3.x
- Libraries: pandas, numpy, nltk, scikit-learn, joblib

### Running the Classifier
The trained model and vectorizer are saved using `joblib`.

```python
import joblib

# Load the saved vectorizer and model
vectorizer, model = joblib.load('spam_classifier.pkl')

# Test a new message
new_msg = ["Congratulations! You won a prize."]
transformed = vectorizer.transform(new_msg)
prediction = model.predict(transformed)

print("Spam" if prediction[0] == 1 else "Ham")
