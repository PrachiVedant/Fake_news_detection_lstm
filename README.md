# Fake News Detection using LSTM

This project aims to detect fake news using an LSTM-based neural network. The workflow includes data preprocessing, text encoding, embedding, model training, and evaluation. The dataset is sourced from [Kaggle: Fake News Dataset by rajatkumar30](https://www.kaggle.com/datasets/rajatkumar30/fake-news).

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Workflow Summary](#workflow-summary)
- [Requirements](#requirements)
- [How to Run](#how-to-run)
- [Results](#results)
- [References](#references)

---

## Project Overview

The notebook `lstm.ipynb` implements a pipeline to classify news articles as **FAKE** or **REAL**. The main steps are:
- Data loading and exploratory analysis
- Text preprocessing (cleaning, stemming, stopwords removal)
- One-hot encoding and padding for sequence modeling
- Word Embedding representation
- LSTM-based model building and training
- Model evaluation using confusion matrix and classification report

## Dataset

- **Source:** [Kaggle Fake News Dataset](https://www.kaggle.com/datasets/rajatkumar30/fake-news)
- **Size:** 6335 articles
- **Columns:**
  - `title`: News headline
  - `text`: News article content
  - `label`: Ground truth (FAKE/REAL)

## Workflow Summary

1. **Data Loading and Exploration**
   - Import the dataset and perform initial data exploration to understand the data distribution, missing values, and class balance.

2. **Text Preprocessing**
   - Clean the text data by removing punctuation, converting text to lowercase, and retaining only alphabetic characters using regular expressions.
   - Remove stopwords and apply stemming using NLTK to reduce words to their root form.
   - Handle missing values and ensure the dataset is ready for modeling.

3. **Text Encoding and Sequence Preparation**
   - Encode the cleaned text using Keras' `one_hot` function, converting words to integer representations with a fixed vocabulary size.
   - Pad the encoded sequences to ensure all inputs are of uniform length suitable for LSTM networks.

4. **Word Embedding**
   - Apply Keras' `Embedding` layer to map each integer-encoded word to a dense vector representation, capturing semantic relationships between words.

5. **Model Building and Training**
   - Construct an LSTM-based neural network using Keras Sequential API.
   - The architecture includes an Embedding layer, LSTM layer, and Dense output layer for binary classification.
   - Train the model on the processed dataset, monitoring accuracy and loss.

6. **Model Evaluation**
   - Evaluate the model using a confusion matrix and a classification report (precision, recall, F1-score).
   - Analyze the results to assess the model's ability to distinguish fake news from real news.

## Requirements

- Python 3.x
- pandas
- numpy
- nltk
- tensorflow (>=2.x)
- scikit-learn

Install dependencies with:
```sh
pip install pandas numpy nltk tensorflow scikit-learn
```

Download NLTK stopwords (if not downloaded automatically):
```python
import nltk
nltk.download('stopwords')
```

## How to Run

1. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/rajatkumar30/fake-news) and extract to your working directory.
2. Open and run `lstm.ipynb` in Jupyter Notebook or Google Colab.
3. The notebook will execute all steps from data loading, preprocessing, training, to evaluation.

## Results

- The notebook outputs a confusion matrix and a classification report after model evaluation.
- These metrics provide insights into the model's performance in detecting fake vs real news.

## References

- Dataset: [Kaggle - Fake News Dataset by rajatkumar30](https://www.kaggle.com/datasets/rajatkumar30/fake-news)
- LSTM for Text Classification: [Keras Documentation](https://keras.io/examples/nlp/lstm_text_classification/)
- NLTK: [https://www.nltk.org/](https://www.nltk.org/)

---

