"""
preprocess.py
-------------
Text cleaning utilities for the language detector.

Why we keep it simple:
  - Lowercasing helps normalize English.
  - Stripping extra whitespace removes noise.
  - We do NOT aggressively remove Unicode characters because non-Latin
    scripts (Hindi, Japanese, Malayalam) rely on them.
"""

import re


def clean_text(text: str) -> str:
    """
    Clean a text string before feature extraction.

    Steps:
        1. Convert to lowercase  (helps English; harmless for other scripts)
        2. Remove digits          (numbers don't help identify language)
        3. Remove basic ASCII punctuation (keep Unicode letters intact)
        4. Collapse multiple spaces into one and strip edges

    Parameters
    ----------
    text : str
        Raw input text.

    Returns
    -------
    str
        Cleaned text.
    """
    text = text.lower()
    text = re.sub(r"[0-9]", "", text)                 # remove digits
    text = re.sub(r"[!\"#$%&'()*+,\-./:;<=>?@\[\]^_`{|}~]", "", text)  # ASCII punctuation
    text = re.sub(r"\s+", " ", text).strip()           # collapse whitespace
    return text
