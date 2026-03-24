"""
predict.py
----------
Load the saved model and vectorizer, then predict the language of a given text.
If the model is not confident enough, it reports "Unknown / Not Recognized".

Usage (as a module):
    from src.predict import predict_language
    result, confidence = predict_language("Hello how are you")
    print(result)       # → "English"
    print(confidence)   # → 0.98
"""

import os
import joblib
import sys
import numpy as np

# allow importing preprocess from the same package
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

# ── paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "language_model.pkl")
VEC_PATH   = os.path.join(BASE_DIR, "models", "vectorizer.pkl")

# ── confidence threshold ──────────────────────────────────────────────────
# If the model's max probability is below this, we say "Unknown".
# With 5 language classes, random guessing gives 20%, so 30% is a
# reasonable floor that still catches genuinely unknown input.
CONFIDENCE_THRESHOLD = 0.30

# ── lazy-load globals (loaded once on first call) ─────────────────────────
_model = None
_vectorizer = None


def _load():
    """Load the model and vectorizer from disk (once)."""
    global _model, _vectorizer
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}.\n"
                "Run  python src/train.py  first to train the model."
            )
        _model      = joblib.load(MODEL_PATH)
        _vectorizer = joblib.load(VEC_PATH)


def predict_language(text: str) -> tuple:
    """
    Predict the language of the given text.

    Parameters
    ----------
    text : str
        A sentence or short paragraph.

    Returns
    -------
    tuple (str, float)
        (predicted_language, confidence)
        If confidence < CONFIDENCE_THRESHOLD, predicted_language will be
        "Unknown / Not Recognized".
    """
    _load()
    cleaned = clean_text(text)

    if not cleaned.strip():
        return ("Unknown / Not Recognized", 0.0)

    # The TF-IDF vectorizer uses character n-grams of length 2–4,
    # so inputs shorter than 2 characters produce zero features.
    if len(cleaned.strip()) < 2:
        return ("Too short to detect (need at least 2 characters)", 0.0)

    features = _vectorizer.transform([cleaned])

    # Get probability for each class
    probabilities = _model.predict_proba(features)[0]
    max_prob = np.max(probabilities)
    predicted_class = _model.classes_[np.argmax(probabilities)]

    if max_prob < CONFIDENCE_THRESHOLD:
        return ("Unknown / Not Recognized", round(max_prob, 4))

    return (predicted_class, round(max_prob, 4))


# ── quick self-test ────────────────────────────────────────────────────────
if __name__ == "__main__":
    samples = [
        "Hello how are you",
        "नमस्ते आप कैसे हैं",
        "നിനക്ക് സുഖമാണോ",
        "bhai let's go market se kuch leke aate hain",   # Hinglish
        "njan today class miss cheythu because of rain", # Manglish
        "Привет как дела",          # Russian  → should be Unknown
        "Bonjour comment ça va",   # French   → should be Unknown
    ]
    for s in samples:
        lang, conf = predict_language(s)
        print(f"{s:50s} → {lang}  (confidence: {conf:.2%})")
