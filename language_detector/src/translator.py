"""
translator.py
-------------
Translation wrapper for code-switched text.

Uses deep-translator (Google Translate) to translate mixed-language
text into a target language.

Usage (as a module):
    from src.translator import translate_text, translate_code_switched
    result = translate_text("bhai kya haal hai", target="en")
    print(result)
"""

import os
import sys

# allow importing from the same package
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from code_switch import analyze_code_switching

# ── Language code mapping ─────────────────────────────────────────────────
LANG_CODES = {
    "English":   "en",
    "Hindi":     "hi",
    "Malayalam": "ml",
}

TARGET_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "ml": "Malayalam",
}


def translate_text(text: str, source: str = "auto", target: str = "en") -> dict:
    """
    Translate text from source language to target language.

    Parameters
    ----------
    text : str
        Text to translate.
    source : str
        Source language code ('auto', 'en', 'hi', 'ml').
    target : str
        Target language code ('en', 'hi', 'ml').

    Returns
    -------
    dict
        {
            "original": str,
            "translated": str,
            "source_lang": str,
            "target_lang": str,
            "success": bool,
            "error": str or None
        }
    """
    try:
        from deep_translator import GoogleTranslator
        translator = GoogleTranslator(source=source, target=target)
        translated = translator.translate(text)
        return {
            "original": text,
            "translated": translated,
            "source_lang": source,
            "target_lang": target,
            "success": True,
            "error": None,
        }
    except ImportError:
        return {
            "original": text,
            "translated": None,
            "source_lang": source,
            "target_lang": target,
            "success": False,
            "error": "deep-translator not installed. Run: pip install deep-translator",
        }
    except Exception as e:
        return {
            "original": text,
            "translated": None,
            "source_lang": source,
            "target_lang": target,
            "success": False,
            "error": str(e),
        }


def translate_code_switched(sentence: str, target: str = "en") -> dict:
    """
    Detect code-switching and translate the full sentence to the target language.

    Parameters
    ----------
    sentence : str
        Mixed-language input text.
    target : str
        Target language code ('en', 'hi', 'ml').

    Returns
    -------
    dict
        {
            "analysis": dict,      # from analyze_code_switching()
            "translation": dict,   # from translate_text()
            "target_lang": str,
        }
    """
    analysis = analyze_code_switching(sentence)
    translation = translate_text(sentence, source="auto", target=target)

    return {
        "analysis": analysis,
        "translation": translation,
        "target_lang": TARGET_NAMES.get(target, target),
    }


def format_translation(result: dict) -> str:
    """
    Format translation result for CLI display.

    Parameters
    ----------
    result : dict
        Output from translate_code_switched().

    Returns
    -------
    str
        Formatted, human-readable string.
    """
    BOLD = "\033[1m"
    RESET = "\033[0m"
    GREEN = "\033[92m"
    RED = "\033[91m"

    lines = []

    analysis = result["analysis"]
    translation = result["translation"]

    lines.append(f"\n  {BOLD}📝  Original:{RESET}    {analysis['sentence']}")
    lines.append(f"  {BOLD}🔀  Mix Type:{RESET}    {analysis['mix_type']}")

    if translation["success"]:
        lines.append(f"  {BOLD}🌐  Translated:{RESET}  {GREEN}{translation['translated']}{RESET}")
        lines.append(f"  {BOLD}🎯  Target:{RESET}      {result['target_lang']}")
    else:
        lines.append(f"  {RED}❌  Translation failed: {translation['error']}{RESET}")

    lines.append("")
    return "\n".join(lines)


# ── Self-test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_sentences = [
        ("bhai let's go market se kuch leke aate hain", "en"),
        ("njan today class miss cheythu because of rain", "en"),
        ("arre yaar exam ke liye padhai nahi hui", "en"),
        ("can you please mera homework kar do", "hi"),
        ("Hello how are you doing today", "hi"),
    ]

    print("=" * 60)
    print("  TRANSLATOR — SELF TEST")
    print("=" * 60)

    for sent, target in test_sentences:
        result = translate_code_switched(sent, target=target)
        print(format_translation(result))
        print("-" * 60)
