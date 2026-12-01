"""The language a voice reply is spoken in, for a caller that switches voices
by a marker at the start of each reply (``<lang:hi> ...``).

Such a caller can change language at any turn, and the ``source_lang`` it sends
is only a hint: the reply language is identified from the caller's words, before
the turn, so the marker goes out first and the whole turn (canned lines,
pretranslation, the translator) uses it.

The question is which language the caller wants the reply in, not which
script the words came in: an explicit request ("I want to speak in Hindi",
"Hindi mein baat karo", "ગુજરાતીમાં વાત કરો") wins over the language and script
of the words, and romanized Hindi, Gujarati or Marathi is that language, not
English.

The identification is one plain-prompt call on the voice pre-translation tier
(Gemma): the caller's words, the session's last reply language and the hint in;
one language code out. No grammar or response format: a code is read from the
text. When that call fails, times out or names no code, ``decide`` stands in,
with no model:

1. A language the caller asks for: a language name in any script or romanized
   ("Hindi", "gujrati", "ગુજરાતીમાં", "হিন্দিতে"), after dropping the one a
   negation points at ("I don't understand Gujarati, speak in Hindi" is Hindi;
   "I don't know Gujarati" names none). Exactly one must remain.
2. The language the words are in: by script, Devanagari as Hindi or Marathi by
   their common words; Latin of three words or more by common romanized Hindi,
   Gujarati, Marathi and English words. Too little to tell ("ok", "haan", a
   number, Latin words of none of those) gives nothing.
3. The session's last reply language, kept in Redis per ``session_id``.
4. The ``source_lang`` the caller sent.
"""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass
from typing import Optional

from app.core.cache import build_cache_key, redis_client
from helpers.utils import get_logger

logger = get_logger(__name__)

#: The reply languages the marker may name: chat's languages (gu, en, hi, mr, bn,
#: pa) and Kannada, which the voice client asked for.
REPLY_LANGS = ("en", "gu", "hi", "mr", "bn", "pa", "kn")
_NAMES_EN = {
    "en": "English", "gu": "Gujarati", "hi": "Hindi", "mr": "Marathi",
    "bn": "Bengali", "pa": "Punjabi", "kn": "Kannada",
}

#: How long a call's reply language is kept; a call never outlives this.
_TTL_SECONDS = 60 * 60 * 4

# Language names, as speech-to-text writes them in each script (Devanagari,
# Gujarati, Bengali, Gurmukhi, Kannada). Matched at the start of a word, for case
# endings: ગુજરાતીમાં, मराठीत, ಕನ್ನಡದಲ್ಲಿ, হিন্দিতে.
_NAMES = {
    "hi": ("हिंदी", "हिन्दी", "હિન્દી", "હિંદી", "হিন্দি", "হিন্দী", "ਹਿੰਦੀ", "ಹಿಂದಿ"),
    "mr": ("मराठी", "મરાઠી", "মারাঠি", "মারাঠী", "ਮਰਾਠੀ", "ಮರಾಠಿ"),
    "gu": ("गुजराती", "ગુજરાતી", "গুজরাটি", "গুজরাতি", "ਗੁਜਰਾਤੀ", "ಗುಜರಾತಿ"),
    "en": (
        "इंग्लिश", "अंग्रेजी", "अंग्रेज़ी", "इंग्रजी", "ઇંગ્લિશ", "ઈંગ્લિશ", "ઇંગ્લીશ", "અંગ્રેજી",
        "ইংরেজি", "ইংরেজী", "ইংলিশ", "ਅੰਗਰੇਜ਼ੀ", "ਅੰਗਰੇਜੀ", "ਇੰਗਲਿਸ਼", "ಇಂಗ್ಲಿಷ್",
    ),
    "kn": ("कन्नड", "કન્નડ", "কন্নড়", "কন্নড", "ਕੰਨੜ", "ಕನ್ನಡ"),
    "bn": ("বাংলা", "বাঙালি", "বাঙ্গালি", "बंगाली", "बांग्ला", "બંગાળી", "ਬੰਗਾਲੀ", "ಬಂಗಾಳಿ"),
    "pa": ("ਪੰਜਾਬੀ", "पंजाबी", "પંજાબી", "পাঞ্জাবি", "পাঞ্জাবী", "ಪಂಜಾಬಿ"),
}
# Romanized names, with the spellings speech-to-text uses ("gujrati", "panjabi").
_LATIN_NAMES = {
    "hi": "hindi", "mr": "marathi", "gu": "guj(?:a|e)?rati", "en": "(?:english|inglish|angrezi|angreji)",
    "kn": "kannad", "bn": "(?:bengali|bangla|bangali)", "pa": "(?:punjabi|panjabi)",
}
_NAME_TOKEN_RE = {
    code: re.compile("^(?:" + "|".join([*map(re.escape, names), _LATIN_NAMES[code]]) + ")", re.IGNORECASE)
    for code, names in _NAMES.items()
}
# Words that negate the language name nearest them: "I don't understand Gujarati",
# "हिंदी नहीं आती". An English negation points ahead on a tie, an Indian one back.
_NEGATIONS_AHEAD = frozenset("not don't dont can't cant cannot never".split())
_NEGATIONS_BACK = frozenset(
    "नहीं नही नाही नको નથી નહીં નહિ নয় না নেই ਨਹੀਂ ಇಲ್ಲ ಬೇಡ nahi nahin nai nathi nahiye".split()
)
# Postpositions after a name ("Hindi mein", "ગુજરાતી માં") do not count as distance.
_POSTPOSITIONS = frozenset("में मे मध्ये માં मा mein me ma maa mai ਵਿੱਚ vich te in".split())
_TOKEN_RE = re.compile(r"[^\s,.;:!?।|\"()]+")

_SCRIPTS = {
    "gu": re.compile(r"[\u0A80-\u0AFF]"),
    "kn": re.compile(r"[\u0C80-\u0CFF]"),
    "bn": re.compile(r"[\u0980-\u09FF]"),
    "pa": re.compile(r"[\u0A00-\u0A7F]"),
    "deva": re.compile(r"[\u0900-\u097F]"),
}
_LATIN_WORD_RE = re.compile(r"[A-Za-z']{2,}")
# Common romanized words of one language, as speech-to-text writes them. Shared
# words count for each language they belong to; the most hits win.
_ROMAN_WORDS = {
    "hi": frozenset(
        "hai hain mein mujhe mujhko meri mera mere hamare hamari aapka aapki kya kaise kitna kitne kitni nahi nahin "
        "batao bataiye bataye karo karu karun karna raha rahi rahe hoon hun ko ki ka ke se aur bhi gaay gai bhains "
        "doodh dudh bukhar chahiye wala wali kyun kyon abhi baat baare jawab bolo"
        .split()
    ),
    "gu": frozenset(
        "che chhe nathi maari mari maru maro mara mane tame tamne tamaru shu kem ketla ketli ketlu aapti aapto aape "
        "aapo ne nu ni thi ma maa vaat karo bhens bhes gaay dudh taav aave kevi rite ane khorak khati khay hatu hati "
        "bolo javab"
        .split()
    ),
    "mr": frozenset(
        "aahe ahe aahet ahet majhya majhi majha maza mazi mazya mala tumhi tumchya kay kasa kashi kiti nahi naahi "
        "ani gaila gaayla mhais mhashi mhashila sanga bola zhala zhali hota hoti taap"
        .split()
    ),
    "en": frozenset(
        "the is are am my i you we how what many much do does have has cow cows buffalo buffaloes milk not eating "
        "please can will me to of in and for with it this that when why where which want speak talk reply answer "
        "tell about give know understand don't dont"
        .split()
    ),
}
_WORD_RE = re.compile(r"[\u0900-\u097F]+")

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
    """The one reply language the caller asks for, else None.

    Each negation drops the name nearest it (postpositions not counted), so
    "I don't understand Gujarati, speak in Hindi" asks for Hindi and
    "I don't know Gujarati" asks for none."""
    tokens = [t for t in _TOKEN_RE.findall(text) if t.lower() not in _POSTPOSITIONS]
    names: dict[int, str] = {}
    for i, token in enumerate(tokens):
        for code, pattern in _NAME_TOKEN_RE.items():
            if pattern.match(token):
                names[i] = code
                break
    for i, token in enumerate(tokens):
        word = token.lower()
        if word in _NEGATIONS_AHEAD or word in _NEGATIONS_BACK:
            ahead = word in _NEGATIONS_AHEAD
            # Nearest name; on a tie, ahead for English negations, back for Indian ones.
            nearest = min(names, key=lambda j: (abs(j - i), (j < i) if ahead else (j > i)), default=None)
            if nearest is not None and abs(nearest - i) <= 4:
                del names[nearest]
    wanted = set(names.values())
    return wanted.pop() if len(wanted) == 1 else None


def _romanized_language(text: str) -> Optional[str]:
    """The language of Latin-letter words by their common words: hi, gu, mr or en."""
    words = [w.lower() for w in _LATIN_WORD_RE.findall(text)]
    hits = {code: sum(w in vocab for w in words) for code, vocab in _ROMAN_WORDS.items()}
    best = max(hits, key=hits.get)
    if hits[best] >= 2 and all(n < hits[best] for code, n in hits.items() if code != best):
        return best
    return None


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
        return _romanized_language(text), False
    return None, False


@dataclass(frozen=True)
class ReplyLanguage:
    code: str  # the reply language, one of REPLY_LANGS
    source: str  # the language the words are in, for pretranslation
    reason: str  # model | requested | spoken | session | source_lang (logged, no words)
    changed: bool  # differs from the session's last reply language
    lid_ms: float = 0.0  # time spent identifying it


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


_LID_SYSTEM_PROMPT = (
    "You decide which language a phone caller wants the reply in. The caller's words come from speech-to-text "
    "and the reply language is one of: " + ", ".join(f"{c} ({n})" for c, n in _NAMES_EN.items()) + ". "
    "Speech-to-text writes words in any letters: Hindi in Latin or Gujarati letters, Gujarati in Latin letters, "
    "and so on. Judge the meaning of the words, never the letters.\n"
    "Rules, in order:\n"
    "1. If the caller asks to talk or be answered in a language, answer that language, whatever language and "
    "letters the request itself is in: 'please answer in Hindi' is hi, 'Hindi mein samjhao' is hi, "
    "'Gujarati please' is gu, 'मराठीत सांगा' is mr. A language the caller says they do not understand or do not "
    "want is not a request for it.\n"
    "2. Otherwise answer the language the caller is speaking. Hindi, Gujarati or Marathi written in Latin letters "
    "is that language, not English: 'gaay ko kya khilana chahiye' is hi, 'bhens ne shu khavdavu' is gu. "
    "Answer en only for English sentences. Hindi and Marathi share Devanagari letters: decide by the words.\n"
    "3. If the words are too few or too neutral to tell (a greeting, yes, no, ok, haan, a number, a name), "
    "answer the previous reply language.\n"
    "Answer with the language code only: one of " + ", ".join(REPLY_LANGS) + ". No other words."
)
_CODE_RE = re.compile(r"\b(" + "|".join(REPLY_LANGS) + r")\b")
#: The identification's budget: over it, ``decide`` answers instead.
LID_TIMEOUT_SECONDS = 2.0
LID_MAX_OUTPUT_TOKENS = 8


def _lid_messages(text: str, kept: Optional[str], hint: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": _LID_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Previous reply language: {kept or 'none'}\n"
                f"Language the client expects: {hint}\n"
                f"Caller said: {text.strip()}"
            ),
        },
    ]


def parse_code(raw: str) -> Optional[str]:
    """The language code a model answer names, else None."""
    found = _CODE_RE.search((raw or "").strip().lower())
    return found.group(1) if found else None


async def identify(text: str, kept: Optional[str], hint: str, session_id: str) -> Optional[str]:
    """The reply language from the voice pre-translation tier, or None when it
    failed, timed out or named no code. One attempt, plain prompt."""
    from app.llm_core import Step
    from app.llm_core import context as llm_context
    from app.llm_core.config_model import StepClientKind

    try:
        execution = await llm_context(session_id, surface="voice")
        target = execution.target(Step.PRE_TRANSLATION, client_kind=StepClientKind.RAW_OPENAI)
        response = await asyncio.wait_for(
            target.handle.chat.completions.create(
                model=target.model_name,
                messages=_lid_messages(text, kept, hint),
                max_completion_tokens=LID_MAX_OUTPUT_TOKENS,
                temperature=0,
            ),
            timeout=LID_TIMEOUT_SECONDS,
        )
        raw = response.choices[0].message.content or ""
    except Exception as exc:
        logger.warning("Reply language identification failed - session_id=%s error=%s", session_id, type(exc).__name__)
        return None
    code = parse_code(raw)
    if code is None:
        logger.warning("Reply language identification named no code - session_id=%s output_chars=%s", session_id, len(raw))
    return code


async def resolve(session_id: str, text: str, source_lang: str) -> ReplyLanguage:
    """The reply language for this turn, kept for the session's next turn.
    Redis trouble only loses the kept language, and a failed identification
    falls back to ``decide``; neither fails the turn."""
    key = _key(session_id)
    kept: Optional[str] = None
    try:
        raw = await redis_client.get(key)
        kept = raw.decode() if isinstance(raw, bytes) else raw
    except Exception as exc:
        logger.warning("Reading the reply language failed - session_id=%s error=%s", session_id, type(exc).__name__)
    kept = kept if kept in REPLY_LANGS else None
    hint = (source_lang or "gu").strip().lower()
    started = time.perf_counter()
    fallback = decide(text or "", kept, hint)
    code = await identify(text, kept, hint, session_id) if (text or "").strip() else None
    lid_ms = (time.perf_counter() - started) * 1000.0
    if code is None:
        lang = ReplyLanguage(fallback.code, fallback.source, fallback.reason, fallback.changed, lid_ms)
    else:
        # Pretranslation reads the words' own language; English skips it.
        spoken, devanagari = spoken_language(text or "")
        source = spoken or ((code if code in ("hi", "mr") else "hi") if devanagari else code)
        lang = ReplyLanguage(code, source, "model", kept is not None and code != kept, lid_ms)
    try:
        await redis_client.set(key, lang.code, ex=_TTL_SECONDS)
    except Exception as exc:
        logger.warning("Keeping the reply language failed - session_id=%s error=%s", session_id, type(exc).__name__)
    return lang
