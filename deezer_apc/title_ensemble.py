from collections import defaultdict
from functools import lru_cache

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn

from .data import canonical_title
from .retrieval import highest, spaced_sample


TITLE_ENSEMBLE_FEATURES = (
    "multilingual_title_neighbors", "title_term_track_affinity", "title_seed_neighbors",
)


# These are music, mood and activity concepts. Artist names still have their own
# unmodified retrieval channel in the main recommender.
CONCEPTS = {
    "love": "amor amour amore liebe ask sevgi 愛 사랑 爱",
    "sad": "triste tristes traurig mutsuz verdrietig 悲しい tristezza tristezas",
    "happy": "heureux heureuse feliz felices felice froh glucklich mutlu",
    "party": "fiesta festa soiree fete balada partii",
    "relax": "detente relajacion relajante relajado relaxante entspannt entspannung rilassante rasslablenie",
    "sleep": "sommeil dormir sueno sonno schlaf uyku 眠り 睡眠",
    "workout": "entrainement entrenamiento gimnasio treino academia palestra allenamento antrenman spor",
    "study": "etude revisions estudiar estudio studiare estudo lernt lernmusik 공부 勉強",
    "summer": "ete verano verao estate sommer yaz 夏",
    "winter": "hiver invierno inverno wintermuzik kış",
    "night": "nuit noche noite notte nacht gece",
    "morning": "matin manana manha mattina morgen sabah",
    "christmas": "noel navidad natal natale weihnachten yilbasi クリスマス",
    "dance": "danse bailar danca danza tanzen dans baile",
    "wedding": "mariage boda casamento nozze hochzeit dugun",
    "classical": "classique clasica clasico classica classico klassik klasik クラシック 古典",
    "acoustic": "acoustique acustica acustico akustik",
    "guitar": "guitare guitarra chitarra gitarre gitar",
    "piano": "klavier piyano ピアノ 피아노",
    "french": "francais francaise francaises franceses francesa frances franco franzosisch",
    "spanish": "espanol espanola espanoles espagnol espagnole spanisch",
    "portuguese": "portugues portuguesa portugais portugaise portoghese",
    "brazilian": "brasileiro brasileira bresilien bresilienne brazilianmusic brasil",
    "italian": "italiano italiana italienne italienisch italiennes",
    "german": "deutsch deutsche allemand allemande aleman alemana",
    "turkish": "turk turkce turc turque turco turca",
    "arabic": "arabe arabisch arabo arap عربي عربية",
    "japanese": "japonais japonaise japones japonesa giapponese japanisch 日本語",
    "korean": "coreano coreana coreen coreenne koreanisch 한국어",
}
ALIASES = {word: key for key, words in CONCEPTS.items() for word in words.split()}
FILLER = frozenset({"de", "la", "el", "los", "las", "le", "les", "des", "du", "di", "do", "da", "das", "dos",
                    "the", "of", "pour", "para", "per", "y", "et", "and", "und", "for", "mi", "my"})


def multilingual_title(title):
    words = canonical_title(title).split()
    return " ".join(ALIASES.get(word, word) for word in words)


def title_terms(title):
    words = title.split()
    unigrams = [word for word in words if len(word) > 1 and word not in FILLER]
    phrases = [f"{left} {right}" for left, right in zip(words, words[1:]) if left not in FILLER and right not in FILLER]
    return dict.fromkeys(unigrams + phrases)


def sorted_scores(ids, scores):
    order = np.argsort(ids)
    return ids[order], scores[order]


class TitleEnsemble:
    def __init__(self, matrix, titles, catalog, threads):
        self.matrix = matrix
        self.threads = threads
        self.lengths = np.diff(matrix.indptr)
        frequency = np.bincount(matrix.indices, minlength=matrix.shape[1]).astype(np.float32)
        self.track_prior = (frequency + 8.0) ** -0.28
        self.empty = (np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32))

        self.docs = {}
        codes = np.empty(len(titles), dtype=np.int32)
        for row, title in enumerate(titles):
            document = multilingual_title(title) if title else ""
            codes[row] = self.docs.setdefault(document, len(self.docs))
        self.rows = np.argsort(codes, kind="stable").astype(np.int32)
        self.counts = np.bincount(codes, minlength=len(self.docs))
        self.offsets = np.r_[0, self.counts.cumsum()]
        self.term_docs = defaultdict(list)
        for title, code in self.docs.items():
            for term in title_terms(title):
                self.term_docs[term].append(code)
        self.term_counts = {term: int(self.counts[ids].sum()) for term, ids in self.term_docs.items()}
        self.indexes = []
        if any(self.docs):
            for options in (
                {"analyzer": "char", "ngram_range": (2, 5), "max_features": 100_000},
                {"ngram_range": (1, 2), "token_pattern": r"(?u)\b\w+\b", "max_features": 85_000},
            ):
                vectorizer = TfidfVectorizer(dtype=np.float32, lowercase=False, sublinear_tf=True, **options)
                try:
                    postings = vectorizer.fit_transform(self.docs).T.tocsr()
                except ValueError as exc:
                    if "empty vocabulary" not in str(exc):
                        raise
                    continue
                self.indexes.append((vectorizer, postings))

        self._term_track_scores = lru_cache(maxsize=8192)(self._term_track_scores)

    def _neighbors(self, titles):
        matches = {title: {} for title in titles}
        for vectorizer, index in self.indexes:
            for start in range(0, len(titles), 256):
                batch = titles[start:start + 256]
                matrix = sp_matmul_topn(vectorizer.transform(batch), index, top_n=45,
                                       threshold=0.08, sort=True, n_threads=min(self.threads, 4))
                for i, title in enumerate(batch):
                    lo, hi = matrix.indptr[i:i + 2]
                    scores = matches[title]
                    for doc, score in zip(matrix.indices[lo:hi], matrix.data[lo:hi]):
                        scores[doc] = max(scores.get(doc, 0.0), float(score))
        for title in titles:
            if title in self.docs:
                matches[title][self.docs[title]] = 1.45
        return matches

    def _neighbor_rows(self, scores):
        rows, weights = [], []
        for code, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:42]:
            sample = spaced_sample(self.rows[self.offsets[code]:self.offsets[code + 1]], 650 if score > 1 else 38)
            if not len(sample):
                continue
            rows.append(sample)
            weights.append(np.full(len(sample), score ** 2.25 / (len(sample) + 7) ** 0.42, np.float32))
        if not rows:
            return self.empty
        rows, weights = np.concatenate(rows), np.concatenate(weights)
        weights /= np.sqrt(self.lengths[rows] + 5)
        return rows, weights

    def _scores(self, playlists, weights, limit):
        if playlists.nnz == 0:
            return self.empty
        tracks = np.asarray(playlists.indices, dtype=np.int32)
        unique, inv, support = np.unique(tracks, return_inverse=True, return_counts=True)
        scores = np.bincount(inv, weights=np.repeat(weights, np.diff(playlists.indptr))).astype(np.float32)
        scores *= np.sqrt(support / (support + 1.5)) * self.track_prior[unique]
        return sorted_scores(*highest(unique, scores, limit))

    def _term_track_scores(self, term):
        docs = np.asarray(self.term_docs[term], dtype=np.int32)
        edges = np.r_[0, np.cumsum(self.counts[docs])]
        count = int(edges[-1])
        size = min(900, count)
        positions = np.arange(size, dtype=np.int64) * count // size
        slots = np.searchsorted(edges[1:], positions, side="right")
        rows = self.rows[self.offsets[docs[slots]] + positions - edges[slots]]
        weights = 1.0 / np.sqrt(self.lengths[rows] + 5)
        ids, scores = self._scores(self.matrix[rows], weights, 450)
        return ids, scores / (size + 8) ** 0.55

    def _term_affinity(self, title):
        terms = [term for term in title_terms(title) if term in self.term_counts]
        terms.sort(key=lambda term: (self.term_counts[term], " " not in term))
        if not terms:
            return self.empty
        sources = []
        for term in terms[:6]:
            ids, scores = self._term_track_scores(term)
            count = self.term_counts[term]
            frequency_weight = np.clip(np.log1p(len(self.rows) / count), 1, 7)
            sources.append((ids, scores * frequency_weight * (1.25 if " " in term else 1.0)))
        ids, offsets = np.unique(np.concatenate([ids for ids, _ in sources]), return_inverse=True)
        values = np.concatenate([values for _, values in sources])
        total = np.bincount(offsets, weights=values).astype(np.float32)
        return sorted_scores(*highest(ids, total, 750))

    def _conditioned(self, query, rows, weights):
        if not len(rows) or not len(query.seeds):
            return self.empty
        playlists = self.matrix[rows]
        lengths = np.diff(playlists.indptr)
        seeds = np.sort(query.seeds)
        positions = np.searchsorted(seeds, playlists.indices)
        matched = seeds[np.minimum(positions, len(seeds) - 1)] == playlists.indices
        overlap = np.bincount(np.repeat(np.arange(len(rows)), lengths)[matched], minlength=len(rows))
        keep = np.flatnonzero(overlap)
        if not len(keep):
            return self.empty
        return self._scores(playlists[keep], weights[keep] * overlap[keep] ** 1.5, 650)

    def prepare(self, queries):
        keys = {query.title: multilingual_title(query.title) for query in queries if query.title}
        unique = list(dict.fromkeys(key for key in keys.values() if key))
        matches = self._neighbors(unique)
        cache = {}
        for title, scores in matches.items():
            rows, weights = self._neighbor_rows(scores)
            neighbors = self._scores(self.matrix[rows], weights, 900) if len(rows) else self.empty
            cache[title] = (rows, weights, neighbors, self._term_affinity(title))

        results = []
        for query in queries:
            title = keys.get(query.title, "")
            if title not in cache:
                results.append((self.empty,) * len(TITLE_ENSEMBLE_FEATURES))
                continue
            rows, weights, neighbors, terms = cache[title]
            results.append((neighbors, terms, self._conditioned(query, rows, weights)))
        return results

    def features(self, query, row, prepared, candidate_ids):
        values = np.zeros((len(candidate_ids), len(TITLE_ENSEMBLE_FEATURES)), dtype=np.float32)
        for column, (tracks, scores) in enumerate(prepared[row]):
            if not len(tracks):
                continue
            positions = np.searchsorted(tracks, candidate_ids)
            positions = np.minimum(positions, len(tracks) - 1)
            mask = tracks[positions] == candidate_ids
            values[mask, column] = scores[positions[mask]]
        return values

    def candidates(self, query, row, prepared):
        ids = np.unique(np.concatenate([tracks for tracks, _ in prepared[row]]))
        if not len(ids):
            return self.empty
        ids = ids[~np.isin(ids, query.seeds)]
        if not len(ids):
            return self.empty
        features = self.features(query, row, prepared, ids)
        features /= np.maximum(features.max(axis=0), 1e-8)
        score = features @ np.asarray([1.0, 0.65, 1.35], dtype=np.float32)
        return highest(ids, score, 700)
