# 🌐 Language Detector & Code-Switch Analyzer

A **Pattern Recognition** project that detects the language of text, identifies **code-switching** (Hinglish/Manglish), and translates mixed-language text.

**Supported Languages:** English · Hindi · Malayalam · Hinglish · Manglish

---

## Table of Contents

1. [Quick Start](#quick-start)
2. [Features](#features)
3. [How It Works — The Big Picture](#how-it-works--the-big-picture)
4. [Detailed Explanation of Each Step](#detailed-explanation-of-each-step)
5. [Code-Switching Detection](#code-switching-detection)
6. [Translation](#translation)
7. [Project Structure](#project-structure)
8. [Code Walkthrough](#code-walkthrough)

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the dataset
python data/generate_dataset.py

# 3. Train the model (also generates plots)
python src/train.py

# 4. Run the language detector
python app.py
```

---

## Features

### 1. 🔍 Language Detection
Detect what language a sentence is written in with a confidence score.

```
Enter text: Hello how are you
  ➜  Predicted Language: English  (confidence: 98%)

Enter text: नमस्ते आप कैसे हैं
  ➜  Predicted Language: Hindi  (confidence: 99%)
```

### 2. 🔀 Code-Switching Detector (Hinglish / Manglish)
Detect when someone mixes languages in a single sentence. The system breaks the sentence into words, classifies each word's language, and reports the mix type with percentages.

```
Input: bhai let's go market se kuch leke aate hain

🏷️  Word Tags:  [Hindi]bhai [English]let's [English]go [English]market [Hindi]se [Hindi]kuch [Hindi]leke [Hindi]aate [Hindi]hain

🔀  Mix Type:  Hinglish (English + Hindi)

📊  Language Distribution:
     Hindi        █████████████░░░░░░░  66.7%
     English      ██████░░░░░░░░░░░░░░  33.3%

✅  Code-switching detected!
```

### 3. 🌐 Translation
Translate any text (including mixed-language) to English, Hindi, or Malayalam using Google Translate.

```
Original:    arre yaar exam ke liye padhai nahi hui
Mix Type:    Hinglish (English + Hindi)
Translated:  Hey friend, I haven't studied for the exam.
Target:      English
```

---

## How It Works — The Big Picture

```
┌─────────────┐      ┌──────────────┐      ┌────────────┐      ┌───────────┐
│  Raw Text   │ ───▶ │ Preprocessing│ ───▶ │  TF-IDF    │ ───▶ │   ML      │ ───▶  Predicted
│  (input)    │      │ (clean_text) │      │ (features) │      │  Model    │       Language
└─────────────┘      └──────────────┘      └────────────┘      └───────────┘
```

**In plain English:**

1. You give the system a sentence.
2. The sentence is **cleaned** (lowercased, punctuation removed, spaces normalized).
3. The cleaned sentence is converted to **numbers** using TF-IDF character n-grams (explained below).
4. A trained **machine learning model** looks at these numbers and predicts the language.

---

## Detailed Explanation of Each Step

### Step 1: Dataset

Every ML model needs data to learn from. Our dataset is a CSV file:

```
Text,Language
Hello how are you,English
नमस्ते कैसे हो,Hindi
നമസ്കാരം,Malayalam
bhai let's go market se kuch leke,Hinglish
njan today class miss cheythu,Manglish
```

We generate **~600 sentences per language** (3,000 total across 5 categories). The script `data/generate_dataset.py` creates this automatically.

---

### Step 2: Text Preprocessing (`src/preprocess.py`)

Before feeding text to the model, we clean it:

| Operation | Why |
|---|---|
| `text.lower()` | "Hello" and "hello" should be treated the same |
| Remove digits | Numbers like "123" appear in all languages — they don't help |
| Remove ASCII punctuation | Commas, periods, etc. are not language-specific |
| Collapse whitespace | "hello   world" → "hello world" |

**Important:** We do NOT remove Unicode characters. Hindi (Devanagari) and Malayalam scripts ARE the signal — removing them would destroy useful information.

---

### Step 3: Feature Extraction — TF-IDF Character N-grams

This is the **core idea** of the project. Computers only understand numbers, so we need to convert text to numbers.

#### What are Character N-grams?

An **n-gram** is a chunk of *n* consecutive characters. For the word `"hello"` with n=2 (bigrams):

```
"he", "el", "ll", "lo"
```

With n=3 (trigrams): `"hel"`, `"ell"`, `"llo"`

We use n-grams of length 2, 3, and 4 (set via `ngram_range=(2,4)`).

#### Why Character N-grams Work for Language Detection

Each language has **distinctive character patterns**:

| Language | Example characters | Common n-grams |
|---|---|---|
| English | a-z, spaces | "th", "the", "ing", "tion" |
| Hindi | अ-ह, ा-ौ | "ने", "है", "में", "करत" |
| Malayalam | അ-ഹ, ാ-ൌ | "ക്ക", "ന്ന", "ുന്നു", "യാണ" |
| Hinglish | Mixed a-z patterns | "hai", "kar", "bha", "mein" |
| Manglish | Mixed a-z patterns | "njan", "anu", "chey", "ukay" |

These patterns are like **fingerprints** — they uniquely identify each language.

#### What is TF-IDF?

**TF-IDF** stands for **Term Frequency – Inverse Document Frequency**.

- **TF (Term Frequency):** How often an n-gram appears in this sentence.
- **IDF (Inverse Document Frequency):** How rare the n-gram is across all sentences.

If an n-gram appears very often in the current sentence but rarely in other sentences, it gets a **high TF-IDF score** — meaning it's a strong distinguishing feature.

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
X_tfidf = vectorizer.fit_transform(texts)
```

---

### Step 4: Model Training

We train **three** classic ML models and compare them:

| Model | How it works | Strength |
|---|---|---|
| **Multinomial Naive Bayes** | Uses Bayes' theorem with feature independence | Very fast, good with text |
| **Logistic Regression** | Learns weights for each feature, uses softmax | Accurate, interpretable |
| **Linear SVM** | Finds optimal hyperplane to separate classes | Excellent for high-dimensional text |

We split data **80% for training** and **20% for testing**. The script auto-selects the best model.

---

### Step 5: Evaluation Metrics

| Metric | What it tells you |
|---|---|
| **Accuracy** | % of predictions that are correct overall |
| **Precision** | Of all sentences predicted as language X, what % are actually X? |
| **Recall** | Of all actual language X sentences, what % did we correctly predict? |
| **F1 Score** | Harmonic mean of precision and recall |
| **Confusion Matrix** | Table showing correct vs. incorrect predictions |

---

## Code-Switching Detection

### What is Code-Switching?

Code-switching is the practice of alternating between two or more languages in a single sentence. Very common in multilingual communities:

- **Hinglish** (Hindi + English): *"bhai let's go market se kuch leke aate hain"*
- **Manglish** (Malayalam + English): *"njan today class miss cheythu because of rain"*

### How the Detector Works

The `src/code_switch.py` module classifies language at the **word level** using two approaches:

1. **Unicode Script Detection:** Identifies Devanagari (Hindi), Malayalam, and Latin characters using Unicode code-point ranges.
2. **Dictionary Lookup:** For romanized (Latin script) words, checks against curated dictionaries of ~150+ romanized Hindi words and ~150+ romanized Malayalam words, plus a common English word list.

### Output

For each sentence, the detector provides:
- **Word-by-word tags** with color coding
- **Language percentages** with visual bars
- **Mix type** classification (Hinglish, Manglish, Pure English, etc.)

---

## Translation

The `src/translator.py` module uses **Google Translate** (via `deep-translator`) to translate mixed-language text to a target language.

**Supported translations:** English ↔ Hindi ↔ Malayalam (any direction)

---

## Project Structure

```
language_detector/
├── data/
│   ├── generate_dataset.py   ← Creates the dataset (5 language categories)
│   └── dataset.csv           ← Generated CSV (3,000 sentences)
├── models/
│   ├── language_model.pkl    ← Saved best ML model
│   ├── vectorizer.pkl        ← Saved TF-IDF vectorizer
│   ├── confusion_matrix.png  ← Confusion matrix plot
│   ├── accuracy_comparison.png ← Model accuracy bar chart
│   └── dataset_distribution.png ← Samples per language
├── src/
│   ├── preprocess.py         ← Text cleaning function
│   ├── train.py              ← Training pipeline
│   ├── predict.py            ← Prediction function
│   ├── code_switch.py        ← Code-switching detection (word-level)
│   └── translator.py         ← Translation wrapper (Google Translate)
├── app.py                    ← CLI interface with menu
├── requirements.txt          ← Python dependencies
└── README.md                 ← This file
```

---

## Code Walkthrough

### `data/generate_dataset.py`

Contains unique sentences for 5 categories (English, Hindi, Malayalam, Hinglish, Manglish). Repeats them to ~600 each, shuffles, and writes to CSV.

### `src/preprocess.py`

`clean_text(text)` — lowercases, removes digits and ASCII punctuation, normalizes whitespace.

### `src/train.py`

Loads CSV, cleans text, builds TF-IDF features, trains 3 models, picks the best, saves `.pkl` files and generates plots.

### `src/predict.py`

Loads saved model/vectorizer. `predict_language(text) → (language, confidence)`.

### `src/code_switch.py`

Word-level language detection using Unicode script ranges + romanized word dictionaries. `analyze_code_switching(sentence) → dict` with word tags, percentages, mix type.

### `src/translator.py`

Translation wrapper using `deep-translator`. `translate_code_switched(sentence, target) → dict` with analysis + translation.

### `app.py`

Menu-driven CLI with 4 options: Language Detection, Code-Switching Detector, Translation, Quit.

---

## Requirements

- Python 3.7+
- pandas, numpy, scikit-learn, matplotlib, seaborn, joblib, deep-translator

```bash
pip install -r requirements.txt
```
