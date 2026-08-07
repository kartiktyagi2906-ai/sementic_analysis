# Comprehensive Code Walkthrough & Line-by-Line Explanation

This document provides an exhaustive, line-by-line and module-by-module explanation of the entire **Semantic Analytics & Emotion AI** codebase.

---

## 1. Dataset Preparation (`src/download_dataset.py`)

### Overview
This script creates a rich multi-class emotion dataset containing text examples annotated across 6 primary emotion categories (*joy, sadness, anger, fear, surprise, love*).

### Code Breakdown:

```python
1: import os
2: import pandas as pd
3: import numpy as np
```
- **Line 1**: Imports Python's built-in `os` module for interacting with file directories.
- **Line 2**: Imports `pandas` as `pd` for creating and manipulating tabular DataFrame objects.
- **Line 3**: Imports `numpy` as `np` for numerical matrix manipulations and random sampling operations.

```python
5: def prepare_dataset(output_dir="dataset"):
6:     os.makedirs(output_dir, exist_ok=True)
7:     raw_path = os.path.join(output_dir, "raw_emotions.csv")
```
- **Line 5**: Defines function `prepare_dataset` accepting the target directory `output_dir` (default: `"dataset"`).
- **Line 6**: `os.makedirs()` safely creates the directory if it does not already exist. `exist_ok=True` prevents raising an error if the directory exists.
- **Line 7**: `os.path.join()` constructs the OS-compliant file path `dataset/raw_emotions.csv`.

```python
9-75:  data_samples = [ ... ]
```
- Defines a initial list of tuples containing seed text examples paired with their ground-truth emotion labels (`joy`, `sadness`, `anger`, `fear`, `surprise`, `love`).

```python
77:    expanded_rows = []
78:    np.random.seed(42)
79-88: modifiers = [...]
```
- **Line 78**: Sets NumPy random seed to `42` ensuring deterministic synthetic expansion reproducibility.
- **Lines 79-88**: Defines linguistic modifiers (e.g., *"Honestly,"*, *"In fact,"*) and intensifiers (e.g., *"really"*, *"extremely"*) to expand seed samples into 1,200+ realistic variations.

```python
90-100: for text, label in data_samples:
           expanded_rows.append({"text": text, "label": label})
           ...
102:    df = pd.DataFrame(expanded_rows).drop_duplicates()
103:    df.to_csv(raw_path, index=False)
```
- **Lines 90-100**: Iterates through seed data, inserting random intensifiers and prefixing sentence modifiers.
- **Line 102**: Converts the list of dictionaries into a Pandas DataFrame and removes duplicate entries.
- **Line 103**: Writes the clean DataFrame to `raw_emotions.csv` without index columns.

---

## 2. Text Preprocessing & Feature Extraction (`src/preprocess.py`)

### Overview
Handles regex text cleaning, NLTK & spaCy tokenization, stopword removal, stemming (Porter & Snowball), lemmatization (WordNet & spaCy `lemma_`), and TF-IDF feature extraction.

### Code Breakdown:

```python
1-8: import re, string, nltk ...
```
- Imports regular expressions (`re`), NLTK corpus loaders, tokenizers, stemmers, lemmatizers, and Scikit-Learn `TfidfVectorizer`.

```python
10-16: def download_nltk_deps():
           resources = ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']
           for res in resources:
               nltk.download(res, quiet=True)
```
- Silently downloads required NLTK corpora binaries if missing on the host machine.

```python
18-40: class TextPreprocessor:
```
- Encapsulates preprocessing utilities.
- `__init__()`: Initializes `PorterStemmer`, `SnowballStemmer("english")`, `WordNetLemmatizer`, NLTK stopwords set, and attempts loading spaCy `en_core_web_sm`.

```python
42-53: def clean_text(self, text: str) -> str:
```
- Lowercases input string.
- Strips URLs using regex `r'https?://\S+|www\.\S+'`.
- Strips HTML tags using `r'<.*?>'`.
- Removes non-alphabetic characters using `r'[^a-zA-Z\s]'`.
- Collapses multiple whitespace spaces into a single space using `r'\s+'`.

```python
55-61: def tokenize(self, text: str) -> list:
```
- Converts cleaned string into tokens using NLTK `word_tokenize()` with fallback to `.split()`.

```python
63-65: def remove_stopwords(self, tokens: list) -> list:
```
- Filters out tokens present in `self.stop_words`.

```python
67-71: def stem_tokens(self, tokens: list, method="porter") -> list:
```
- Applies stemming. If `method="snowball"`, uses Snowball Stemmer; otherwise defaults to Porter Stemmer.

```python
73-75: def lemmatize_tokens(self, tokens: list) -> list:
```
- Applies WordNet dictionary lemmatization to return canonical root forms.

```python
77-104: def spacy_process(self, text: str) -> dict:
```
- Uses spaCy pipeline to extract tokens, `lemma_`, part-of-speech tags (`token.pos_`), and named entities (`doc.ents`).

```python
106-121: def full_pipeline(self, text: str) -> dict:
```
- Chains all preprocessing steps and returns a structured dictionary containing raw text, cleaned text, tokens, no-stop tokens, stems, lemmas, and reconstructed clean string.

```python
123-140: class TFIDFExtractor:
```
- Wraps Scikit-Learn `TfidfVectorizer`.
- Configured with `max_features=1500`, `ngram_range=(1,2)` (unigrams + bigrams), and `sublinear_tf=True` (applies logarithmic scaling $1 + \log(\text{tf})$).

---

## 3. Semantic Analysis Engine (`src/semantics.py`)

### Overview
Extracts keyphrases, performs Named Entity Recognition (NER), computes sentiment polarity and subjectivity using TextBlob, and calculates cosine semantic similarity between texts.

### Code Breakdown:

```python
16-33: def analyze_sentiment(self, text: str) -> dict:
```
- Instantiates `TextBlob(text)`.
- Obtains `polarity` (float in $[-1.0, +1.0]$) and `subjectivity` (float in $[0.0, 1.0]$).
- Maps polarity: $> 0.15 \rightarrow \text{Positive}$, $< -0.15 \rightarrow \text{Negative}$, otherwise $\text{Neutral}$.

```python
35-58: def extract_keywords(self, text: str, top_n: int = 6) -> list:
```
- Fits a local `TfidfVectorizer` over input text tokens.
- Ranks term TF-IDF weights and returns top $N$ keyphrases with their relative importance scores.

```python
60-70: def extract_entities(self, text: str) -> list:
```
- Calls spaCy entity processor and deduplicates entity instances with their labels (`PERSON`, `ORG`, `GPE`, `DATE`, `PRODUCT`).

```python
72-84: def calculate_similarity(self, text1: str, text2: str) -> float:
```
- Transforms `text1` and `text2` into TF-IDF vector representations.
- Computes cosine similarity between vectors:
$$\text{Similarity}(A, B) = \frac{A \cdot B}{\|A\| \|B\|}$$

---

## 4. Machine Learning & Deep Learning Models (`src/models.py`)

### Overview
Defines, trains, serializes, and executes multi-model inference across:
- **Logistic Regression**: Linear classifier with L2 regularization.
- **Multinomial Naive Bayes**: Probabilistic classifier using Bayes' Theorem.
- **Support Vector Machine (SVC)**: Linear support vector classifier with probability estimates.
- **Random Forest**: Ensemble of 100 decision trees.
- **Deep Neural Network (MLP)**: Multi-Layer Perceptron neural net with hidden layer sizes `(128, 64)`.
- **Transformer Classifier**: Hugging Face DistilBERT transformer pipeline.

---

## 5. Evaluation & Plots (`src/evaluate.py`)

### Overview
Computes classification evaluation metrics:
$$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$
$$\text{Precision} = \frac{TP}{TP + FP}$$
$$\text{Recall} = \frac{TP}{TP + FN}$$
$$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

Generates high-resolution visualization charts (`model_comparison.png` and `confusion_matrices.png`) saved to `static/images/`.

---

## 6. Flask Web Server & API (`app.py`)

### Overview
Provides HTTP routes:
- `GET /`: Renders HTML dashboard.
- `POST /api/analyze`: Accepts JSON text input, runs preprocessing, semantics, and multi-model emotion predictions.
- `GET /api/metrics`: Serves JSON containing model benchmark performance tables and image URLs.
- `POST /api/similarity`: Returns text-to-text semantic similarity score.

---

## 7. Frontend Interface (`index.html`, `style.css`, `main.js`)

- **HTML**: Accessible semantic structure featuring interactive tabs, live badge status, metric cards, Chart.js container, and custom table layouts.
- **CSS**: Dark glassmorphic theme, CSS variables for color tokens, HSL gradients, glowing effects, and responsive breakpoints.
- **JavaScript**: Asynchronous `fetch()` calls to Flask backend, dynamic Chart.js chart instantiation/updating, DOM manipulation for tokens/tags, and benchmark auto-refresh.
