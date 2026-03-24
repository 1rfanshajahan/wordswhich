"""
app.py
------
Command-line interface for the Language Detector with
code-switching detection and translation capabilities.

Usage:
    python app.py

Features:
    1. Detect Language       — identify what language a sentence is written in
    2. Code-Switching Detector — detect Hinglish/Manglish word-by-word
    3. Translate Text        — translate mixed-language text to a target language

Type 'quit' or 'exit' at any prompt to stop.
"""

import sys
import os

# Make sure 'src' is importable
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from predict import predict_language
from code_switch import analyze_code_switching, format_analysis
from translator import translate_code_switched, format_translation


def print_menu():
    """Display the main menu."""
    print("\n" + "=" * 55)
    print("  🌐  LANGUAGE DETECTOR & CODE-SWITCH ANALYZER")
    print("=" * 55)
    print("  Supported: English | Hindi | Malayalam")
    print("  Also detects: Hinglish | Manglish (code-switching)")
    print("-" * 55)
    print("  1. 🔍  Detect Language")
    print("  2. 🔀  Code-Switching Detector (Hinglish / Manglish)")
    print("  3. 🌐  Translate Text")
    print("  4. ❌  Quit")
    print("-" * 55)


def detect_language_mode():
    """Mode 1: Simple language detection."""
    print("\n  📝  LANGUAGE DETECTION MODE")
    print("  Type a sentence to detect its language.")
    print("  Type 'back' to return to menu.\n")

    while True:
        try:
            text = input("  Enter text: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Returning to menu...")
            break

        if not text:
            continue
        if text.lower() in ("back", "quit", "exit"):
            break

        language, confidence = predict_language(text)
        print(f"  ➜  Predicted Language: {language}  (confidence: {confidence:.0%})\n")


def code_switch_mode():
    """Mode 2: Code-switching detection with word-level analysis."""
    print("\n  🔀  CODE-SWITCHING DETECTION MODE")
    print("  Detects language mixing (Hinglish, Manglish, etc.)")
    print("  Type 'back' to return to menu.\n")

    while True:
        try:
            text = input("  Enter text: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Returning to menu...")
            break

        if not text:
            continue
        if text.lower() in ("back", "quit", "exit"):
            break

        analysis = analyze_code_switching(text)
        print(format_analysis(analysis))


def translate_mode():
    """Mode 3: Detect code-switching and translate."""
    print("\n  🌐  TRANSLATION MODE")
    print("  Translates mixed-language text to your chosen language.")
    print("  Type 'back' to return to menu.\n")

    # Ask for target language
    print("  Target language options:")
    print("    en → English")
    print("    hi → Hindi")
    print("    ml → Malayalam\n")

    while True:
        try:
            target = input("  Target language (en/hi/ml): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\n  Returning to menu...")
            return

        if target in ("back", "quit", "exit"):
            return
        if target in ("en", "hi", "ml"):
            break
        print("  ⚠️  Invalid choice. Please enter 'en', 'hi', or 'ml'.")

    print(f"\n  ✅  Translating to: {target.upper()}")
    print("  Type 'back' to return to menu.\n")

    while True:
        try:
            text = input("  Enter text: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Returning to menu...")
            break

        if not text:
            continue
        if text.lower() in ("back", "quit", "exit"):
            break

        result = translate_code_switched(text, target=target)
        print(format_translation(result))


def main():
    print_menu()

    while True:
        try:
            choice = input("\n  Choose option (1-4): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye! 👋")
            break

        if choice == "1":
            detect_language_mode()
            print_menu()
        elif choice == "2":
            code_switch_mode()
            print_menu()
        elif choice == "3":
            translate_mode()
            print_menu()
        elif choice == "4" or choice.lower() in ("quit", "exit"):
            print("  Goodbye! 👋")
            break
        else:
            print("  ⚠️  Invalid choice. Please enter 1, 2, 3, or 4.")


if __name__ == "__main__":
    main()
