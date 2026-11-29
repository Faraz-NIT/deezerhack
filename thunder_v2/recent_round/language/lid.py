"""Identify a language only when the text provides enough evidence."""

from collections import Counter, defaultdict
import re
import unicodedata


WORDS = {
    "en": "the you are your know with for have that this from they what would just there when how will were then because love myself tonight don't and it's i'm could want been like out her she eyes again all not come them never gonna",
    "fr": "je suis dans pour avec sous mais nous vous cette quand comme rien moi toi elle elles mon ton sans plus jamais être c'est des mes tes qui les une qu'il pas coeur sais pleure toujours leurs encore",
    "es": "que yo eres estoy estás para por con una quiero todo todos nunca siempre pero eres tus mis tengo tiene donde aquí corazón entre nuestra porque hay cada esta fue amor no más sin contigo",
    "pt": "não você vocês meu minha tudo tenho sou estou está quem pra quando agora ainda você só nós são também mesmo foi pois te amo mais coração gente vou nosso nossa seu meus isso porque cada",
    "de": "ich dich mein meine du bist und der das nicht wie wenn wir nur sind auf mit noch kein dein uns für haben einen einer hier mir dass immer weil jetzt ohne wieder",
    "it": "sono non che per questo questa mio mia gli una sei vorrei nella voglio tuo tua sempre quando come senza adesso ogni amore degli cosa perché così cuore quello tutto",
    "nl": "het een mijn mijn jij bent niet maar voor van als jou zijn wij naar met nog maar geen dan heeft ook altijd zonder weer zelf",
    "sv": "och jag du är inte dig mig det min med för som ska aldrig när har från vill kanske vara",
    "pl": "jest nie mnie się już jak wiem moje nas tylko kiedy jestes ciebie zawsze chcę żeby może przez dla",
    "tr": "ben sen bir için değil bana seni hep şimdi çünkü bizim kadar beni güzel her zaman yine sana yok",
    "id": "aku kamu yang dengan dan tak akan hatiku karena hanya untuk dalam ini kita lagi selalu jika diriku kau semua",
}
TOKEN = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)
FORM = defaultdict(set)
for code, words in WORDS.items():
    for token in words.split():
        FORM[token].add(code)
FORM = {k: next(iter(v)) for k, v in FORM.items() if len(v) == 1}
LANG_NAMES = {
    "en": "english anglais inglesa inglese englisch",
    "fr": "français française françaises french francais francaise francese",
    "es": "español española español españoles espagnol spanish latinoamérica",
    "pt": "português português portuguesa portuguese portugais",
    "it": "italiano italiana italien italian",
    "de": "german deutsch allemand",
    "nl": "dutch néerlandais nederlands",
    "ar": "arabic arabe العربية",
    "ko": "korean coréen 한국어",
    "ja": "japanese japonais 日本語",
    "pl": "polish polski polonais",
    "tr": "turkish turc türkçe",
    "ru": "russian russe русский",
    "hi": "hindi हिंदी",
    "sv": "swedish svenska suédois",
    "id": "indonesian indonésien",
}
# Explicit language mentions only. Country and genre names would conflate other signals.
LANG_NAMES["es"] = LANG_NAMES["es"].replace(" latinoamérica", "")
NAMED = {w: c for c, v in LANG_NAMES.items() for w in v.split()}
TITLE_WORDS = {
    "fr": "chansons chanson chansons préférées préférés favoris préférences écoute écouter musique musiques années",
    "es": "canciones canción favoritas favoritos escuchar escuchando éxitos viejitas",
    "pt": "músicas favoritas ouvir ouvindo sertanejas preferidas",
    "de": "lieder lieblingslieder lieblingsmusik lieblingssongs gehört",
    "it": "canzoni canzone preferite preferiti ascoltare ascoltando",
    "nl": "liedjes favorieten beluisteren",
    "pl": "piosenki ulubione piosenek",
    "tr": "şarkılar şarkıları şarkı enstrümantal",
    "sv": "låtar favoritlåtar spellista",
}
TWORD = defaultdict(set)
for language, items in TITLE_WORDS.items():
    for word in items.split():
        TWORD[word].add(language)


class Detector:
    def __init__(self):
        try:
            import pycld2

            self.library = pycld2
        except ImportError:
            self.library = None
        self.name = (
            "pycld2-reliable-or-abstain"
            if self.library
            else "unique-function-words-and-script"
        )

    def classify(self, text, title=False):
        if not isinstance(text, str) or len(text.strip()) < 3:
            return "", 0
        text = " ".join(text[:1800].casefold().replace("’", "'").split())
        words = TOKEN.findall(text)
        if title:
            specified = {NAMED[w] for w in words if w in NAMED}
            if len(specified) == 1:
                return specified.pop(), 100
            # Lexical markers describe the language of the playlist name itself.
            markers = {
                code for w in words for code in TWORD.get(w, ()) if len(TWORD[w]) == 1
            }
            if len(markers) == 1:
                return markers.pop(), 76
            if (
                len(words) >= 2
                and "my" in words
                and set(words)
                & {"songs", "faves", "favorites", "favourites", "music", "playlist"}
            ):
                return "en", 76
        elif len(text) < 35:
            return "", 0
        if self.library:
            try:
                ok, _, detail = self.library.detect(
                    text, isPlainText=True, bestEffort=False
                )
            except Exception:
                return "", 0
            name, code, pct, _ = detail[0]
            if (
                ok
                and code not in ("un", "xx", "xxx")
                and pct >= 80
                and (not title or len(words) >= 4)
            ):
                return code.split("-")[0].lower(), int(pct)
            return "", 0
        # Script-only bins remain explicitly script-only. Shared Arabic, Cyrillic, and
        # Han scripts cannot be identified as single languages from script alone.
        scripts = Counter()
        for ch in text[:270] if re.search(r"[^\x00-\u02ff]", text) else "":
            if not ch.isalpha():
                continue
            n = unicodedata.name(ch, "")
            for script in (
                "HANGUL",
                "HIRAGANA",
                "KATAKANA",
                "ARABIC",
                "CYRILLIC",
                "CJK",
                "DEVANAGARI",
                "HEBREW",
                "THAI",
                "GREEK",
                "LATIN",
            ):
                if n.startswith(script):
                    scripts[script] += 1
                    break
        if sum(scripts.values()) >= 12:
            dominant, n = scripts.most_common(1)[0]
            if dominant != "LATIN" and n / sum(scripts.values()) >= 0.65:
                return "script_" + dominant.lower(), 85
        hits = [w for w in words if w in FORM]
        count = Counter(FORM[w] for w in hits)
        if not count:
            return "", 0
        lab, n = count.most_common(1)[0]
        alts = sorted(count.values(), reverse=True)
        if (
            n >= 3
            and len({w for w in hits if FORM[w] == lab}) >= 3
            and n >= 2 + (alts[1] if len(alts) > 1 else 0)
            and n / len(hits) >= 0.64
        ):
            return lab, round(100 * n / len(hits))
        return "", 0
