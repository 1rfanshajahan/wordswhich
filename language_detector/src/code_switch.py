"""
code_switch.py
--------------
Detects code-switching (language mixing) in text.

Identifies Hinglish (Hindi + English), Manglish (Malayalam + English),
and other mixed-language patterns at the word level.

Usage (as a module):
    from src.code_switch import analyze_code_switching
    result = analyze_code_switching("bhai let's go market se kuch leke aate hain")
    print(result)
"""

import re
import unicodedata


# ── Unicode script ranges ─────────────────────────────────────────────────

def _is_devanagari(char):
    """Check if a character is in the Devanagari Unicode block (Hindi)."""
    return '\u0900' <= char <= '\u097F'


def _is_malayalam(char):
    """Check if a character is in the Malayalam Unicode block."""
    return '\u0D00' <= char <= '\u0D7F'


def _is_latin(char):
    """Check if a character is a Latin letter."""
    return char.isalpha() and unicodedata.category(char).startswith('L') \
        and not _is_devanagari(char) and not _is_malayalam(char)


# ── Common word lists (romanized) ─────────────────────────────────────────

# Romanized Hindi words commonly found in Hinglish
ROMANIZED_HINDI = {
    # Pronouns & basics
    "mein", "mai", "main", "mera", "meri", "mere", "hum", "humara", "humari",
    "tum", "tumhara", "tumhari", "tumhare", "aap", "aapka", "aapki", "aapke",
    "woh", "wo", "uska", "uski", "uske", "yeh", "ye", "iska", "iski", "iske",
    "kya", "kaun", "kahan", "kab", "kaise", "kyun", "kyunki", "kitna", "kitni",
    # Verbs
    "hai", "hain", "tha", "thi", "the", "hoga", "hogi", "hoge",
    "kar", "karo", "karna", "karte", "karti", "karta", "karke", "kiya", "kiyi",
    "ja", "jao", "jana", "jaate", "jaati", "jaata", "gaya", "gayi", "gaye",
    "aa", "aao", "aana", "aate", "aati", "aata", "aaya", "aayi", "aaye",
    "le", "lo", "lena", "lete", "leti", "leta", "leke", "liya", "liyi",
    "de", "do", "dena", "dete", "deti", "deta", "deke", "diya", "diyi",
    "bol", "bolo", "bolna", "bolte", "bolti", "bolta", "bola", "boli",
    "dekh", "dekho", "dekhna", "dekhte", "dekhti", "dekhta", "dekha", "dekhi",
    "sun", "suno", "sunna", "sunte", "sunti", "sunta", "suna", "suni",
    "kha", "khao", "khana", "khate", "khati", "khata", "khaya", "khayi",
    "pi", "piyo", "peena", "peete", "peeti", "peeta", "piya", "piyi",
    "rakh", "rakho", "rakhna", "rakhte", "rakhti", "rakhta", "rakha", "rakhi",
    "samajh", "samjho", "samajhna", "samjhe", "samjha", "samjhi",
    "soch", "socho", "sochna", "sochte", "sochti", "sochta", "socha", "sochi",
    "baith", "baitho", "baithna", "baithe", "baitha", "baithi",
    "uth", "utho", "uthna", "uthe", "utha", "uthi",
    "chal", "chalo", "chalna", "chalte", "chalti", "chalta", "chala", "chali",
    "ruk", "ruko", "rukna", "rukte", "rukta", "ruka", "ruki",
    "padh", "padho", "padhna", "padhte", "padhti", "padhta", "padha", "padhi",
    "likh", "likho", "likhna", "likhte", "likhti", "likhta", "likha", "likhi",
    "sikh", "sikho", "sikhna", "sikhte", "sikhti", "sikhta", "sikha", "sikhi",
    "mil", "milo", "milna", "milte", "milti", "milta", "mila", "mili",
    "reh", "raho", "rehna", "rehte", "rehti", "rehta", "raha", "rahi",
    "ho", "hona", "hota", "hoti", "hote", "hua", "hui", "huye",
    "lag", "lagta", "lagti", "lagte", "laga", "lagi",
    "ban", "bano", "banna", "bante", "banti", "banta", "bana", "bani",
    "rok", "roko", "rokna", "rokte", "rokta", "roka", "roki",
    "bhaag", "bhaago", "bhaagna", "bhaage", "bhaaga", "bhaagi",
    "so", "sona", "sote", "soti", "sota", "soya", "soyi",
    # Adjectives / adverbs
    "accha", "achi", "ache", "bura", "buri", "bure",
    "bada", "badi", "bade", "chota", "choti", "chote",
    "naya", "nayi", "naye", "purana", "purani", "purane",
    "sab", "sabhi", "sab", "bahut", "zyada", "thoda", "thodi", "thode",
    "abhi", "phir", "tab", "jab", "agar", "toh", "to", "nahi", "na", "mat",
    "sirf", "bas", "bilkul", "sach", "jhooth", "sachchi",
    "pehle", "baad", "saath", "bina", "andar", "bahar",
    "yahan", "wahan", "idhar", "udhar", "kidhar",
    "aaj", "kal", "parso", "abhi", "pehle", "baad",
    "jaldi", "dheere", "achanak", "phirse",
    # Nouns
    "bhai", "behen", "dost", "yaar", "beta", "beti",
    "ghar", "kamra", "dukaan", "bazaar", "sadak",
    "paani", "khana", "dudh", "chai", "roti",
    "gaadi", "bus", "train", "auto", "rickshaw",
    "paisa", "paise", "rupay", "rupee",
    "kaam", "padhai", "naukri", "school", "college",
    "din", "raat", "subah", "shaam", "dopahar",
    "maa", "papa", "pitaji", "mataji", "dada", "dadi", "nana", "nani",
    "baccha", "bachche", "log", "aadmi", "aurat", "ladka", "ladki",
    "desh", "shahar", "gaon", "mohalla",
    "mann", "dil", "dimaag", "aankh", "haath", "pair",
    "baat", "sawaal", "jawaab", "matlab",
    "waqt", "samay", "jagah", "taraf",
    "rishta", "pyaar", "mohabbat", "dosti",
    # Postpositions & particles
    "ka", "ki", "ke", "ko", "se", "me", "mein", "par", "pe",
    "tak", "liye", "wala", "wali", "wale",
    "bhi", "hi", "toh", "na", "ji",
    # Expressions
    "arey", "arre", "oye", "yaar", "haan", "naa",
    "achha", "theek", "sahi", "galat", "pakka",
    "bohot", "bahot", "bahut",
    "kuch", "koi", "har", "hamesha", "kabhi",
    "zaroor", "shayad", "lagbhag",
}

# Romanized Malayalam words commonly found in Manglish
ROMANIZED_MALAYALAM = {
    # Pronouns
    "njan", "njaan", "ente", "enikku", "eniku",
    "nee", "ningal", "ningalude", "thangalude", "thante",
    "avan", "aval", "avar", "avante", "avalude", "avarude",
    "ithu", "athu", "ethu",
    # Verbs
    "aanu", "aane", "aan", "alla", "illai", "illa",
    "undu", "und", "ille", "ila",
    "cheyyuka", "cheyyu", "cheythu", "cheyyum", "cheyyaan",
    "poku", "poyi", "pokum", "pokunnu", "povuka",
    "varu", "vannu", "varum", "varunnu", "varuka",
    "kazhikku", "kazhichu", "kazhikkum", "kazhikkaan",
    "parayuka", "paranju", "parayum", "parayunnu",
    "nokkuka", "nokki", "nokkum", "nokkunnu",
    "kelkkuka", "kettu", "kelkkum", "kelkkunnu",
    "ezhuthuka", "ezhuthi", "ezhuthum", "ezhuthunnu",
    "vayikkuka", "vayichu", "vayikkum", "vayikkunnu",
    "padikkuka", "padichu", "padikkum", "padikkunnu",
    "ariyuka", "arinju", "ariyum", "ariyunnu", "ariyaam",
    "ishtam", "ishtamanu", "ishtamaan",
    "kaanuka", "kandu", "kaanum", "kaanunnu",
    "kodukku", "koduthu", "kodukkum",
    "edukku", "eduthu", "edukkum",
    "thudangu", "thudangi", "thudangum",
    "niruthu", "niruthi", "niruthum",
    "irikku", "irunnu", "irikkum", "irikkunnu",
    "kidakku", "kidannu", "kidakkum",
    "nadakku", "nadannu", "nadakkum", "nadakkunnu",
    "oodu", "odi", "odum", "odunnu",
    "kulikku", "kulichu", "kulikkum",
    "uranguka", "urangi", "urangum",
    "aayi", "aayirunnu", "aakum", "aakan",
    "tharam", "tharum", "thaa", "tharaam",
    "venam", "venda", "vendaam",
    # Adjectives / adverbs
    "nalla", "nallath", "valiya", "cheriya",
    "valare", "valre", "kurachum", "kurachu", "kure",
    "puthiya", "pazhaya",
    "nannayit", "nannaayi", "mosham",
    "ippol", "ippo", "appol", "appo", "pinne", "munne",
    "innu", "innale", "naale",
    "ivide", "avide", "evide",
    "ingane", "angane", "engane",
    "enthinu", "enthu", "entha", "enthaa",
    "ningalku", "enikku",
    # Nouns
    "veedu", "veettil", "muri", "kadha", "padam",
    "amma", "achan", "chechi", "cheta", "chettan", "chechhi",
    "annan", "aniyan", "mol", "mon", "mone", "molle",
    "kootukaran", "kootukari", "ponnu",
    "ooru", "naadu", "desham", "sthanam",
    "vellam", "choru", "chaaya", "kaapi",
    "bus", "vandi", "auto",
    "paisa", "kaasu", "ruppa",
    "pani", "padanam", "joli", "joly",
    "divasam", "raathri", "raavile", "vaikkunneram",
    "manushyan", "sthree", "kutty", "kutti",
    "samayam", "sthalam",
    "sneham", "sugham", "dukham", "vishamam",
    "karyam", "chodyam", "utharam",
    # Postpositions & particles
    "ude", "de", "il", "inu", "nu", "odu", "koode",
    "alle", "ano", "oo", "um", "ee",
    "athe", "anu", "athanu",
    # Expressions
    "da", "di", "myre", "machane", "mone",
    "seri", "sherri", "sheri", "mathi", "madi",
    "athu", "ithu", "enth", "enthu",
    "potte", "poda", "podi",
    "kollam", "adipoli", "kalakki",
    "pwoli", "poli", "superb",
}

# Common English words (high-frequency) for disambiguation
COMMON_ENGLISH = {
    "i", "me", "my", "mine", "we", "our", "ours", "you", "your", "yours",
    "he", "him", "his", "she", "her", "hers", "it", "its",
    "they", "them", "their", "theirs",
    "this", "that", "these", "those",
    "a", "an", "the", "and", "but", "or", "nor", "not", "no", "yes",
    "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "having",
    "do", "does", "did", "doing", "done",
    "will", "would", "shall", "should", "can", "could", "may", "might", "must",
    "if", "then", "else", "when", "where", "how", "what", "which", "who", "whom",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "up", "down",
    "out", "off", "over", "under", "again", "further", "once",
    "here", "there", "all", "each", "every", "both", "few", "more", "most",
    "other", "some", "any", "such", "only", "own", "same", "so", "than", "too",
    "very", "just", "about", "above", "after", "before", "between", "during",
    "go", "going", "went", "gone", "come", "coming", "came",
    "get", "getting", "got", "gotten", "give", "giving", "gave", "given",
    "take", "taking", "took", "taken", "make", "making", "made",
    "know", "knowing", "knew", "known", "think", "thinking", "thought",
    "say", "saying", "said", "see", "seeing", "saw", "seen",
    "want", "need", "like", "love", "hate", "feel", "find", "tell", "ask",
    "work", "call", "try", "leave", "keep", "let", "begin", "show", "hear",
    "play", "run", "move", "live", "believe", "bring", "happen", "write",
    "sit", "stand", "lose", "pay", "meet", "include", "continue", "set",
    "learn", "change", "lead", "understand", "watch", "follow", "stop",
    "read", "spend", "grow", "open", "walk", "win", "teach", "offer",
    "good", "new", "first", "last", "long", "great", "little", "right",
    "big", "small", "old", "young", "high", "low", "large",
    "important", "different", "bad", "early", "late",
    "man", "woman", "child", "children", "boy", "girl",
    "day", "night", "time", "year", "week", "month",
    "world", "life", "hand", "part", "place", "case", "group",
    "company", "system", "program", "question", "home", "water", "room",
    "mother", "father", "brother", "sister", "family", "friend",
    "school", "country", "city", "house", "number", "money", "point",
    "story", "fact", "name", "book", "eye", "job", "word", "side",
    "hello", "hi", "hey", "okay", "ok", "sure", "now", "today", "tomorrow",
    "yesterday", "always", "never", "also", "still", "already", "even",
    "back", "well", "way", "because", "through", "while", "much",
    "many", "really", "actually", "please", "thanks", "thank",
    "morning", "evening", "afternoon",
    "eat", "eating", "drink", "drinking", "sleep", "sleeping",
    "class", "exam", "test", "study", "studying", "market", "shop",
    "movie", "film", "song", "music", "game", "phone", "laptop", "computer",
    "project", "assignment", "homework", "office", "meeting", "party",
    "nice", "cool", "awesome", "amazing", "beautiful", "funny", "happy",
    "sad", "tired", "busy", "free", "ready", "sorry", "miss",
}


# ── Word-level classification ─────────────────────────────────────────────

def detect_script(word: str) -> str:
    """
    Detect the dominant script in a word based on Unicode code points.

    Returns
    -------
    str
        'Devanagari', 'Malayalam', 'Latin', or 'Other'
    """
    scripts = {"Devanagari": 0, "Malayalam": 0, "Latin": 0, "Other": 0}

    for char in word:
        if _is_devanagari(char):
            scripts["Devanagari"] += 1
        elif _is_malayalam(char):
            scripts["Malayalam"] += 1
        elif _is_latin(char):
            scripts["Latin"] += 1
        elif char.isalpha():
            scripts["Other"] += 1

    # Return the script with the most characters
    dominant = max(scripts, key=scripts.get)
    if scripts[dominant] == 0:
        return "Other"
    return dominant


def classify_word(word: str) -> str:
    """
    Classify a single word's language.

    Uses Unicode script detection for native scripts, and
    dictionary lookup for romanized (Latin script) words.

    Returns
    -------
    str
        'English', 'Hindi', 'Malayalam', or 'Ambiguous'
    """
    cleaned = re.sub(r"[^a-zA-Z\u0900-\u097F\u0D00-\u0D7F]", "", word)
    if not cleaned:
        return "Ambiguous"

    script = detect_script(cleaned)

    if script == "Devanagari":
        return "Hindi"
    elif script == "Malayalam":
        return "Malayalam"
    elif script == "Latin":
        lower = cleaned.lower()
        # Check dictionaries — Hindi first (romanized)
        if lower in ROMANIZED_HINDI and lower not in COMMON_ENGLISH:
            return "Hindi"
        elif lower in ROMANIZED_MALAYALAM and lower not in COMMON_ENGLISH:
            return "Malayalam"
        elif lower in COMMON_ENGLISH:
            return "English"
        # If in both Hindi and English, lean English (more common in code-switching)
        elif lower in ROMANIZED_HINDI:
            return "Hindi"
        elif lower in ROMANIZED_MALAYALAM:
            return "Malayalam"
        else:
            # Unknown Latin word — assume English (most common case)
            return "English"
    else:
        return "Ambiguous"


# ── Sentence-level analysis ───────────────────────────────────────────────

def analyze_code_switching(sentence: str) -> dict:
    """
    Analyze a sentence for code-switching.

    Parameters
    ----------
    sentence : str
        Input text, possibly containing mixed languages.

    Returns
    -------
    dict
        {
            "sentence": str,
            "words": [{"word": str, "language": str}, ...],
            "language_counts": {"English": int, "Hindi": int, ...},
            "language_percentages": {"English": float, "Hindi": float, ...},
            "mix_type": str,       # "Hinglish", "Manglish", "Pure English", etc.
            "is_code_switched": bool
        }
    """
    # Split on whitespace, keep punctuation attached for now
    raw_words = sentence.split()

    word_results = []
    lang_counts = {}

    for w in raw_words:
        lang = classify_word(w)
        word_results.append({"word": w, "language": lang})
        if lang != "Ambiguous":
            lang_counts[lang] = lang_counts.get(lang, 0) + 1

    # Calculate percentages
    total = sum(lang_counts.values())
    lang_pcts = {}
    if total > 0:
        for lang, count in lang_counts.items():
            lang_pcts[lang] = round((count / total) * 100, 1)

    # Determine mix type
    languages_present = set(lang_counts.keys())
    is_code_switched = len(languages_present) > 1

    if not is_code_switched:
        if "English" in languages_present:
            mix_type = "Pure English"
        elif "Hindi" in languages_present:
            mix_type = "Pure Hindi"
        elif "Malayalam" in languages_present:
            mix_type = "Pure Malayalam"
        else:
            mix_type = "Unknown"
    else:
        if "English" in languages_present and "Hindi" in languages_present:
            if "Malayalam" in languages_present:
                mix_type = "Multi-lingual (English + Hindi + Malayalam)"
            else:
                mix_type = "Hinglish (English + Hindi)"
        elif "English" in languages_present and "Malayalam" in languages_present:
            mix_type = "Manglish (English + Malayalam)"
        elif "Hindi" in languages_present and "Malayalam" in languages_present:
            mix_type = "Hindi-Malayalam Mix"
        else:
            mix_type = "Mixed"

    return {
        "sentence": sentence,
        "words": word_results,
        "language_counts": lang_counts,
        "language_percentages": lang_pcts,
        "mix_type": mix_type,
        "is_code_switched": is_code_switched,
    }


def format_analysis(analysis: dict) -> str:
    """
    Format the analysis result for CLI display with color tags.

    Parameters
    ----------
    analysis : dict
        Output from analyze_code_switching().

    Returns
    -------
    str
        Formatted, human-readable string.
    """
    # ANSI color codes
    COLORS = {
        "English":   "\033[94m",   # Blue
        "Hindi":     "\033[93m",   # Yellow
        "Malayalam": "\033[92m",   # Green
        "Ambiguous": "\033[90m",   # Gray
    }
    RESET = "\033[0m"
    BOLD = "\033[1m"

    lines = []
    lines.append(f"\n  {BOLD}📝  Input:{RESET} {analysis['sentence']}")

    # Word-by-word breakdown
    tagged_words = []
    for w in analysis["words"]:
        color = COLORS.get(w["language"], "\033[90m")
        tagged_words.append(f"{color}{w['word']}{RESET}")
    lines.append(f"\n  {BOLD}🏷️  Word Tags:{RESET}  {' '.join(tagged_words)}")

    # Legend
    legend_parts = []
    for lang, color in COLORS.items():
        if lang in analysis["language_counts"]:
            legend_parts.append(f"  {color}■ {lang}{RESET}")
    lines.append(f"\n  {BOLD}Legend:{RESET} {'  '.join(legend_parts)}")

    # Mix type
    lines.append(f"\n  {BOLD}🔀  Mix Type:{RESET}  {analysis['mix_type']}")

    # Language percentages
    pct_parts = []
    for lang, pct in sorted(analysis["language_percentages"].items(),
                            key=lambda x: x[1], reverse=True):
        bar_len = int(pct / 5)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        pct_parts.append(f"     {lang:12s} {bar} {pct:5.1f}%")
    if pct_parts:
        lines.append(f"\n  {BOLD}📊  Language Distribution:{RESET}")
        lines.extend(pct_parts)

    # Code-switched?
    if analysis["is_code_switched"]:
        lines.append(f"\n  {BOLD}✅  Code-switching detected!{RESET}")
    else:
        lines.append(f"\n  {BOLD}ℹ️  No code-switching — single language.{RESET}")

    lines.append("")
    return "\n".join(lines)


# ── Self-test ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_sentences = [
        "bhai let's go market se kuch leke aate hain",
        "njan today class miss cheythu because of rain",
        "Hello how are you doing today",
        "मैं आज बहुत खुश हूँ",
        "arre yaar exam ke liye padhai nahi hui",
        "njan innale oru movie kandu it was awesome",
        "can you please mera homework kar do",
        "enikku ivide valare ishtamanu this place is beautiful",
        "നിനക്ക് സുഖമാണോ",
        "yesterday maine bahut kaam kiya I am tired now",
    ]

    print("=" * 60)
    print("  CODE-SWITCHING DETECTOR — SELF TEST")
    print("=" * 60)

    for sent in test_sentences:
        result = analyze_code_switching(sent)
        print(format_analysis(result))
        print("-" * 60)
