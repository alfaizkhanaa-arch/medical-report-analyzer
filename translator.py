import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import time

# ─────────────────────────────────────────
# SUPPORTED LANGUAGES — verified codes
# ─────────────────────────────────────────
LANGUAGES = {
    "English":    "en",
    "Hindi":      "hi",
    "Spanish":    "es",
    "French":     "fr",
    "German":     "de",
    "Arabic":     "ar",
    "Chinese":    "zh-cn",
    "Japanese":   "ja",
    "Korean":     "ko",
    "Portuguese": "pt",
    "Russian":    "ru",
    "Italian":    "it",
    "Turkish":    "tr",
    "Bengali":    "bn",
    "Urdu":       "ur",
}

MAX_CHUNK   = 2000   # smaller chunks = fewer rate limit hits
MAX_RETRIES = 3
RETRY_DELAY = 5.0    # seconds between retries


# ─────────────────────────────────────────
# DETECT AVAILABLE TRANSLATOR
# Priority: googletrans → deep_translator → None
# ─────────────────────────────────────────
TRANSLATOR_ENGINE = None

try:
    from googletrans import Translator as GoogletransTranslator
    _gt = GoogletransTranslator()
    # Quick test
    _gt.translate("test", dest="hi")
    TRANSLATOR_ENGINE = "googletrans"
    print("✅ Translator engine: googletrans")
except Exception:
    pass

if TRANSLATOR_ENGINE is None:
    try:
        from deep_translator import GoogleTranslator as DeepGoogleTranslator
        TRANSLATOR_ENGINE = "deep_translator"
        print("✅ Translator engine: deep_translator")
    except Exception:
        pass

if TRANSLATOR_ENGINE is None:
    print("⚠️ No translation engine available.")
    print("   Run: pip install googletrans==4.0.0rc1")
    print("   Or:  pip install deep-translator")


# ─────────────────────────────────────────
# INTERNAL: chunk text
# ─────────────────────────────────────────
def _chunk_text(text: str, max_len: int = MAX_CHUNK) -> list:
    """Split text into safe chunks."""
    if len(text) <= max_len:
        return [text]

    chunks = []
    while len(text) > max_len:
        split_at = -1
        for sep in [". ", ".\n", "\n\n", "\n", " "]:
            pos = text.rfind(sep, 0, max_len)
            if pos != -1:
                split_at = pos + len(sep)
                break
        if split_at == -1:
            split_at = max_len
        chunks.append(text[:split_at].strip())
        text = text[split_at:].strip()

    if text:
        chunks.append(text)
    return chunks


# ─────────────────────────────────────────
# INTERNAL: translate one chunk
# ─────────────────────────────────────────
def _translate_chunk(chunk: str, target_code: str) -> str:
    """
    Translate a single chunk using available engine.
    Returns original chunk on failure.
    """
    if not chunk.strip():
        return chunk

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # ── Engine 1: googletrans ──
            if TRANSLATOR_ENGINE == "googletrans":
                from googletrans import Translator
                t = Translator()
                result = t.translate(chunk, dest=target_code)
                if result and result.text:
                    return result.text.strip()

            # ── Engine 2: deep_translator ──
            elif TRANSLATOR_ENGINE == "deep_translator":
                from deep_translator import GoogleTranslator
                result = GoogleTranslator(
                    source="auto",
                    target=target_code
                ).translate(chunk)
                if result and result.strip():
                    return result.strip()

            # ── No engine ──
            else:
                return chunk

        except Exception as e:
            err_str = str(e).lower()
            wait = RETRY_DELAY * attempt

            if "too many" in err_str or "rate" in err_str:
                print(
                    f"⚠️ Rate limited — waiting {wait}s "
                    f"(attempt {attempt}/{MAX_RETRIES})"
                )
                time.sleep(wait)

            elif "connection" in err_str or "network" in err_str:
                print(f"⚠️ Network error — waiting {wait}s")
                time.sleep(wait)

            else:
                print(f"⚠️ Translate error: {e} (attempt {attempt})")
                time.sleep(RETRY_DELAY)

    print(f"⚠️ All retries failed — returning original text")
    return chunk


# ─────────────────────────────────────────
# PUBLIC: translate_text
# ─────────────────────────────────────────
def translate_text(
    text: str,
    target_language: str = "English"
) -> str:
    """
    Translate text to target_language.
    Returns original text if translation fails.
    """
    if not text or not text.strip():
        return text or ""

    if TRANSLATOR_ENGINE is None:
        return text + f" [Translation unavailable — install googletrans]"

    target_code = LANGUAGES.get(target_language)
    if not target_code:
        print(f"⚠️ Unknown language: '{target_language}'")
        return text

    if target_code == "en":
        return text  # Already English — no-op

    try:
        chunks     = _chunk_text(text)
        translated = []

        for i, chunk in enumerate(chunks):
            print(
                f"   Translating chunk {i+1}/{len(chunks)} "
                f"({len(chunk)} chars) → {target_language}"
            )
            t = _translate_chunk(chunk, target_code)
            translated.append(t)

            # Delay between chunks to avoid rate limit
            if i < len(chunks) - 1:
                time.sleep(1.0)

        result = " ".join(translated)
        print(f"✅ Translated → {target_language}")
        return result

    except Exception as e:
        print(f"⚠️ translate_text failed: {e}")
        return text


# ─────────────────────────────────────────
# PUBLIC: translate_list
# ─────────────────────────────────────────
def translate_list(
    items: list,
    target_language: str = "English"
) -> list:
    """
    Translate a list of strings.
    Adds delay between items to avoid rate limiting.
    """
    if not items:
        return []

    result = []
    for i, item in enumerate(items):
        try:
            t = translate_text(str(item), target_language)
            result.append(t)
            # Delay between list items
            if i < len(items) - 1:
                time.sleep(0.8)
        except Exception as e:
            print(f"⚠️ translate_list item {i+1} error: {e}")
            result.append(str(item))

    return result


# ─────────────────────────────────────────
# PUBLIC: get_language_code
# ─────────────────────────────────────────
def get_language_code(language_name: str) -> str:
    """Return language code for a given name."""
    return LANGUAGES.get(language_name, "en")


# ─────────────────────────────────────────
# PUBLIC: test_translation
# ─────────────────────────────────────────
def test_translation() -> bool:
    """
    Quick connectivity + engine test.
    Returns True if translation works.
    """
    if TRANSLATOR_ENGINE is None:
        print("❌ No translation engine installed.")
        return False

    try:
        result = _translate_chunk("Hello", "hi")
        ok = bool(result and result.strip() and result != "Hello")
        print(
            f"✅ Translation test "
            f"({'PASS' if ok else 'FAIL'}) "
            f"engine={TRANSLATOR_ENGINE} → '{result}'"
        )
        return ok
    except Exception as e:
        print(f"❌ Translation test FAILED: {e}")
        return False