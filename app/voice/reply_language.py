"""The language a voice reply is spoken in, for a caller that switches voices
by a marker at the start of each reply (``<lang:hi> ...``).

Such a caller can change language at any turn, and the ``source_lang`` it sends
does not say which: the reply language is read from the caller's words. In
order:

1. A language the caller names ("Hindi", "હિન્દીમાં", "मराठीत बोला", "ಕನ್ನಡ"):
   exactly one, and not next to a negation ("I don't know Gujarati").
2. The language the words are in: Gujarati or Kannada script; Devanagari is
   Hindi or Marathi by their common words; Latin, three words or more, is
   English. Too little to tell ("ok", a number) gives nothing.
3. The session's last reply language, kept in Redis per ``session_id``.
4. The ``source_lang`` the caller sent.

No model call: it runs before the turn, so the marker can go out first and the
whole turn (canned lines, pretranslation, the translator) uses the language.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from app.core.cache import build_cache_key, redis_client
from helpers.utils import get_logger

logger = get_logger(__name__)

#: The reply languages the marker may name, as the caller's voices are configured.
REPLY_LANGS = ("hi", "mr", "gu", "en", "kn")

#: How long a call's reply language is kept; a call never outlives this.
_TTL_SECONDS = 60 * 60 * 4

# Language names, as speech-to-text writes them in each script. Matched inside a
# word too, for case endings: ગુજરાતીમાં, मराठीत, ಕನ್ನಡದಲ್ಲಿ.
_NAMES = {
    "hi": ("हिंदी", "हिन्दी", "હિન્દી", "હિંદી", "ಹಿಂದಿ"),
    "mr": ("मराठी", "મરાઠી", "ಮರಾಠಿ"),
    "gu": ("गुजराती", "ગુજરાતી", "ಗುಜರಾತಿ"),
    "en": ("इंग्लिश", "अंग्रेजी", "अंग्रेज़ी", "इंग्रजी", "ઇંગ્લિશ", "ઈંગ્લિશ", "ઇંગ્લીશ", "અંગ્રેજી", "ಇಂಗ್ಲಿಷ್"),
    "kn": ("कन्नड", "કન્નડ", "ಕನ್ನಡ"),
}
_LATIN_NAMES = {"hi": "hindi", "mr": "marathi", "gu": "gujarati", "en": "english", "kn": "kannada"}
_LATIN_NAME_RE = {code: re.compile(rf"\b{name}", re.IGNORECASE) for code, name in _LATIN_NAMES.items()}
# A named language next to one of these is the one the caller does not want.
_NEGATION_RE = re.compile(
    r"नहीं|नही|नाही|નથી|નહીં|નહિ|ಇಲ್ಲ|ಬೇಡ|\bnot?\b|\bdon'?t\b|\bnahi\b|\bnahin\b",
    re.IGNORECASE,
)

_SCRIPTS = {
    "gu": re.compile(r"[઀-૿]"),
    "kn": re.compile(r"[ಀ-೿]"),
    "deva": re.compile(r"[ऀ-ॿ]"),
}
_LATIN_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_WORD_RE = re.compile(r"[ऀ-ॿ]+")

# Common words of one of the two Devanagari languages and not the other.
_MARATHI_WORDS = frozenset(
    "आहे आहेत नाही माझ्या माझी माझा माझे मला तुमच्या तुमची तुमचा तुमचे तुम्हाला तुम्ही आम्ही आमच्या "
    "आमची आमचा काय कसा कशी कसे किती झाले झाला झाली आणि पण होते होता होती नको हवे सांगा द्या करा "
    "बोला म्हैस म्हशी म्हशीला गाईला जनावरे जनावरं किंवा कुठे केव्हा कोणते येत आहोत".split()
)
_HINDI_WORDS = frozenset(
    "है हैं था थी थे नहीं नही क्या कितने कितना कितनी मेरे मेरी मेरा आपके आपकी आपका मुझे हमें "
    "और में से को की के बताओ बताइए बताइये बोलो बोलिए करो करें चाहिए भैंस बहुत कैसे कैसा क्यों "
    "अभी यह वह ये वो लिए हूं हूँ रहा रही रहे गया गई".split()
)
_MARATHI_SUFFIXES = ("च्या", "मध्ये")


def marker(code: str) -> str:
    """The marker chunk, with the space that ends it."""
    return f"<lang:{code}> "


def requested_language(text: str) -> Optional[str]:
    """The one reply language the caller names, unless negated; else None."""
    named = {
        code
        for code, names in _NAMES.items()
        if any(name in text for name in names) or _LATIN_NAME_RE[code].search(text)
    }
    if len(named) != 1 or _NEGATION_RE.search(text):
        return None
    return named.pop()


def _devanagari_language(text: str) -> Optional[str]:
    words = _WORD_RE.findall(text)
    marathi = sum(w in _MARATHI_WORDS or w.endswith(_MARATHI_SUFFIXES) for w in words)
    hindi = sum(w in _HINDI_WORDS for w in words)
    if marathi > hindi:
        return "mr"
    if hindi > marathi:
        return "hi"
    return None


def spoken_language(text: str) -> tuple[Optional[str], bool]:
    """(language the words are in, or None; whether they are in Devanagari).

    The second value lets a Devanagari utterance with no telling words keep a
    Hindi or Marathi session, rather than fall to a Gujarati or English one."""
    counts = {script: len(pattern.findall(text)) for script, pattern in _SCRIPTS.items()}
    script = max(counts, key=counts.get)
    if counts[script]:
        if script == "deva":
            return _devanagari_language(text), True
        return script, False
    if len(_LATIN_WORD_RE.findall(text)) >= 3:
        return "en", False
    return None, False


@dataclass(frozen=True)
class ReplyLanguage:
    code: str  # the reply language, one of REPLY_LANGS
    source: str  # the language the words are in, for pretranslation
    reason: str  # requested | spoken | session | source_lang (logged, no words)
    changed: bool  # differs from the session's last reply language


def _key(session_id: str) -> str:
    return build_cache_key(f"{session_id}_voice_reply_lang")


def decide(text: str, kept: Optional[str], source_lang: str) -> ReplyLanguage:
    """The reply language for ``text``, given the session's last one (``kept``)."""
    sent = (source_lang or "gu").strip().lower()
    if sent not in REPLY_LANGS:
        sent = "gu"
    spoken, devanagari = spoken_language(text or "")
    requested = requested_language(text or "")
    if requested:
        code, reason = requested, "requested"
    elif spoken:
        code, reason = spoken, "spoken"
    elif devanagari:
        # Hindi or Marathi, and the words do not tell which.
        code = next((c for c in (kept, sent) if c in ("hi", "mr")), "hi")
        reason = "session" if code == kept else "source_lang"
    elif kept in REPLY_LANGS:
        code, reason = kept, "session"
    else:
        code, reason = sent, "source_lang"
    if spoken:
        source = spoken
    elif devanagari:
        source = code if code in ("hi", "mr") else "hi"
    else:
        source = code
    return ReplyLanguage(code=code, source=source, reason=reason, changed=kept is not None and code != kept)


async def resolve(session_id: str, text: str, source_lang: str) -> ReplyLanguage:
    """The reply language for this turn, kept for the session's next turn.
    Redis trouble only loses the kept language; it never fails the turn."""
    key = _key(session_id)
    kept: Optional[str] = None
    try:
        raw = await redis_client.get(key)
        kept = raw.decode() if isinstance(raw, bytes) else raw
    except Exception as exc:
        logger.warning("Reading the reply language failed - session_id=%s error=%s", session_id, type(exc).__name__)
    lang = decide(text, kept if kept in REPLY_LANGS else None, source_lang)
    try:
        await redis_client.set(key, lang.code, ex=_TTL_SECONDS)
    except Exception as exc:
        logger.warning("Keeping the reply language failed - session_id=%s error=%s", session_id, type(exc).__name__)
    return lang
