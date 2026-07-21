from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path

WORD_RE = re.compile(r"[a-z0-9']+")
SECTION_RE = re.compile(r"\[[^\]]+\]")
BIGRAM_RE = re.compile(r"[a-z0-9']+\s+[a-z0-9']+")
CORE_PREFIXES = (
    "taylorswift",
    "fearless",
    "speaknow",
    "red",
    "1989",
    "reputation",
    "lover",
    "folklore",
    "evermore",
    "midnights",
    "thetorturedpoetsdepartment",
)
SPECIAL_PREFIXES = (
    "themoreloverchapter",
    "themoreredtaylorsversionchapter",
    "themorefearlesstaylorsversionchapter",
    "thecruelestsummer",
    "alltoowell10minuteversiontheshortfilmep",
    "messageinabottlefatmaxgremixtaylorsversion",
    "antiheroremixes",
    "lavenderhazeremixes",
    "carolinafromthemotionpicturewherethecrawdadsing",
    "thelakes7singlerecordstoredayexclusive",
    "folklorethelongpondstudiosessionsrecordstoredayexclusive",
    "speaknowworldtourlive",
)
COMMON_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "had",
    "has",
    "have",
    "he",
    "her",
    "him",
    "i",
    "if",
    "in",
    "is",
    "it",
    "its",
    "me",
    "my",
    "of",
    "on",
    "or",
    "our",
    "she",
    "so",
    "that",
    "the",
    "their",
    "them",
    "there",
    "they",
    "this",
    "to",
    "was",
    "we",
    "were",
    "what",
    "when",
    "which",
    "who",
    "will",
    "with",
    "you",
    "your",
}
NOISE_WORDS = {
    "contributors",
    "translation",
    "translations",
    "lyrics",
    "lyric",
    "genius",
    "taylor",
    "swift",
    "liveget",
    "tickets",
    "songwriter",
    "album",
    "albums",
    "embed",
    "youtube",
    "apple",
    "music",
}


def clean_name(name: str) -> str:
    return Path(name).stem.replace("_", " ").strip()


def clean_genius_lyrics(text: str) -> str:
    """Remove the most common Genius scraping artifacts."""
    text = re.sub(r".*?Contributors.*?Lyrics", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = text.replace("You might also like", "")
    text = re.sub(r"\d+Embed\s*$", "", text, flags=re.IGNORECASE)
    return text.strip()


def strip_section_labels(text: str) -> str:
    return SECTION_RE.sub("", text)


def normalize_text(text: str) -> str:
    return " ".join(WORD_RE.findall(text.lower()))


def normalize_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def infer_album_family(folder_name: str) -> str:
    slug = normalize_slug(folder_name)
    mapping = [
        ("thetorturedpoetsdepartment", "The Tortured Poets Department"),
        ("midnights", "Midnights"),
        ("evermore", "Evermore"),
        ("folklore", "Folklore"),
        ("lover", "Lover"),
        ("reputation", "Reputation"),
        ("1989", "1989"),
        ("red", "Red"),
        ("speaknow", "Speak Now"),
        ("fearless", "Fearless"),
        ("taylorswift", "Taylor Swift"),
        ("thelakes", "the lakes"),
        ("thecruelestsummer", "The Cruelest Summer"),
        ("alltoowell10minuteversion", "All Too Well (10 Minute Version)"),
        ("carolinafromthemotionpicturewhere the crawdadssing", "Carolina"),
    ]
    for prefix, label in mapping:
        if slug.startswith(prefix.replace(" ", "")):
            return label
    return clean_name(folder_name)


@dataclass(frozen=True)
class SongRecord:
    album_folder: str
    album_family: str
    track: str
    path: str
    clean_text: str
    normalized_text: str
    word_count: int
    line_count: int
    char_count: int


@dataclass
class SearchResult:
    track: str
    album_family: str
    album_folder: str
    path: str
    count: int
    matched_lines: list[str]


class LyricIntelligence:
    def __init__(self, albums_dir: str = "./data/Albums"):
        self.albums_dir = albums_dir
        self.records: list[SongRecord] = []
        self._records_by_album: dict[str, list[SongRecord]] = defaultdict(list)
        self._album_slug_index: dict[str, str] = {}
        self._vocabulary: Counter[str] = Counter()
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.albums_dir):
            raise FileNotFoundError(f"Could not find lyric directory at {self.albums_dir}")

        for root, _, files in os.walk(self.albums_dir):
            album_folder = os.path.basename(root)
            folder_slug = normalize_slug(album_folder)
            if not folder_slug.startswith(CORE_PREFIXES) and not folder_slug.startswith(SPECIAL_PREFIXES):
                continue
            if folder_slug.startswith("speaknowworldtourlive"):
                continue

            album_family = infer_album_family(album_folder)

            for file in files:
                if not file.endswith(".txt"):
                    continue

                file_path = os.path.join(root, file)
                track_name = clean_name(file)

                try:
                    with open(file_path, "r", encoding="utf-8") as handle:
                        raw_text = handle.read()
                except UnicodeDecodeError:
                    with open(file_path, "r", encoding="latin-1") as handle:
                        raw_text = handle.read()

                clean_text = clean_genius_lyrics(raw_text)
                lyric_only = strip_section_labels(clean_text)
                normalized = normalize_text(lyric_only)
                words = WORD_RE.findall(lyric_only.lower())
                lines = [line.strip() for line in lyric_only.splitlines() if line.strip()]

                record = SongRecord(
                    album_folder=album_folder,
                    album_family=album_family,
                    track=track_name,
                    path=file_path,
                    clean_text=clean_text,
                    normalized_text=normalized,
                    word_count=len(words),
                    line_count=len(lines),
                    char_count=len(lyric_only),
                )
                self.records.append(record)
                self._records_by_album[album_family].append(record)
                self._album_slug_index.setdefault(normalize_slug(album_family), album_family)
                self._album_slug_index.setdefault(normalize_slug(album_folder), album_family)
                self._vocabulary.update(words)

    def _normalize_query(self, query: str) -> str:
        return normalize_text(query)

    def _correct_query(self, query: str) -> str:
        tokens = WORD_RE.findall(query.lower())
        corrected: list[str] = []
        vocab = set(self._vocabulary.keys())

        for token in tokens:
            if token in vocab or len(token) <= 2 or token.isdigit():
                corrected.append(token)
                continue

            matches = get_close_matches(token, vocab, n=1, cutoff=0.84)
            corrected.append(matches[0] if matches else token)

        return " ".join(corrected).strip()

    def _phrase_count(self, text: str, phrase: str) -> int:
        if not phrase:
            return 0
        return text.count(phrase)

    def _token_counter(self, text: str) -> Counter[str]:
        return Counter(WORD_RE.findall(text.lower()))

    def _bigram_counter(self, text: str) -> Counter[str]:
        tokens = WORD_RE.findall(text.lower())
        bigrams = Counter()
        for left, right in zip(tokens, tokens[1:]):
            if left in COMMON_STOPWORDS or right in COMMON_STOPWORDS:
                continue
            if left in NOISE_WORDS or right in NOISE_WORDS:
                continue
            bigrams[f"{left} {right}"] += 1
        return bigrams

    def _best_lines(self, record: SongRecord, phrase: str, limit: int = 3) -> list[str]:
        phrase_lower = phrase.lower()
        lines = [line.strip() for line in record.clean_text.splitlines() if line.strip()]
        matched = [line for line in lines if phrase_lower in line.lower()]
        if matched:
            return matched[:limit]

        tokens = phrase_lower.split()
        if not tokens:
            return []

        fuzzy = [
            line
            for line in lines
            if all(token in line.lower() for token in tokens)
        ]
        return fuzzy[:limit]

    def _record_priority(self, album_folder: str, track: str) -> int:
        haystack = f"{album_folder} {track}".lower()
        if any(
            token in haystack
            for token in [
                "prologue",
                "linernotes",
                "live",
                "remix",
                "acoustic",
                "phonememo",
                "booklet",
                "commentary",
            ]
        ):
            return 1
        return 0

    def exact_phrase_search(self, query: str) -> list[SearchResult]:
        normalized = self._normalize_query(query)
        if not normalized:
            return []

        grouped: dict[tuple[str, str], SearchResult] = {}

        for record in self.records:
            count = self._phrase_count(record.normalized_text, normalized)
            if count <= 0:
                continue

            key = (record.album_family.lower(), record.track.lower())
            lines = self._best_lines(record, query)
            if key not in grouped:
                grouped[key] = SearchResult(
                    track=record.track,
                    album_family=record.album_family,
                    album_folder=record.album_folder,
                    path=record.path,
                    count=count,
                    matched_lines=lines,
                )
            else:
                grouped[key].count += count
                if lines:
                    existing = grouped[key].matched_lines
                    for line in lines:
                        if line not in existing:
                            existing.append(line)

        return sorted(
            grouped.values(),
            key=lambda item: (
                self._record_priority(item.album_folder, item.track),
                -item.count,
                item.album_family.lower(),
                item.track.lower(),
            ),
        )

    def fuzzy_phrase_search(self, query: str) -> list[SearchResult]:
        corrected = self._correct_query(query)
        if corrected and corrected != normalize_text(query):
            matches = self.exact_phrase_search(corrected)
            if matches:
                return matches
        return self.exact_phrase_search(query)

    def phrase_counts_by_album(self, phrase: str) -> list[tuple[str, int]]:
        normalized = self._normalize_query(phrase)
        totals: Counter[str] = Counter()
        for record in self.records:
            count = self._phrase_count(record.normalized_text, normalized)
            if count:
                totals[record.album_family] += count
        return totals.most_common()

    def phrase_counts_by_song(self, phrase: str) -> list[SearchResult]:
        return self.exact_phrase_search(phrase)

    def word_frequency_by_song(self, word: str) -> list[dict]:
        normalized = self._normalize_query(word).strip()
        if not normalized:
            return []

        rows = []
        for record in self.records:
            counts = self._token_counter(record.normalized_text)
            count = counts.get(normalized, 0)
            if count:
                rows.append(
                    {
                        "track": record.track,
                        "album": record.album_family,
                        "count": count,
                    }
                )
        return sorted(rows, key=lambda row: (-row["count"], row["album"].lower(), row["track"].lower()))

    def word_frequency_by_album(self, word: str) -> list[dict]:
        normalized = self._normalize_query(word).strip()
        if not normalized:
            return []

        totals: Counter[str] = Counter()
        for record in self.records:
            count = self._token_counter(record.normalized_text).get(normalized, 0)
            if count:
                totals[record.album_family] += count
        return [{"album": album, "count": count} for album, count in totals.most_common()]

    def top_words_for_song(self, track_query: str, limit: int = 10) -> list[dict]:
        matches = self._find_song_records(track_query)
        if not matches:
            return []
        record = matches[0]
        counts = self._token_counter(record.normalized_text)
        rows = [
            {"word": word, "count": count}
            for word, count in counts.items()
            if word not in COMMON_STOPWORDS and len(word) > 1
        ]
        return sorted(rows, key=lambda row: (-row["count"], row["word"]))[:limit]

    def top_words_for_album(self, album_query: str, limit: int = 10) -> list[dict]:
        records = self._find_album_records(album_query)
        if not records:
            return []
        counts: Counter[str] = Counter()
        for record in records:
            counts.update(
                word
                for word in WORD_RE.findall(record.normalized_text)
                if word not in COMMON_STOPWORDS and word not in NOISE_WORDS and len(word) > 1
            )
        return [{"word": word, "count": count} for word, count in counts.most_common(limit)]

    def top_phrases_for_album(self, album_query: str, limit: int = 10, min_count: int = 2) -> list[dict]:
        records = self._find_album_records(album_query)
        if not records:
            return []
        counts: Counter[str] = Counter()
        for record in records:
            counts.update(phrase for phrase, count in self._bigram_counter(record.normalized_text).items() if count >= 1)
        rows = [
            {"phrase": phrase, "count": count}
            for phrase, count in counts.items()
            if count >= min_count
            and phrase.split()[0] not in COMMON_STOPWORDS
            and phrase.split()[1] not in COMMON_STOPWORDS
            and phrase.split()[0] not in NOISE_WORDS
            and phrase.split()[1] not in NOISE_WORDS
        ]
        return sorted(rows, key=lambda row: (-row["count"], row["phrase"]))[:limit]

    def corpus_dashboard(self) -> dict:
        return {
            "song_count": len(self.records),
            "album_count": len(self._records_by_album),
            "top_albums_by_words": self.album_rankings(metric="total_words", limit=5),
            "top_albums_by_lines": self.album_rankings(metric="total_lines", limit=5),
            "longest_songs": [
                {
                    "track": rec.track,
                    "album": rec.album_family,
                    "words": rec.word_count,
                }
                for rec in self.song_ranking(metric="word_count", limit=5)
            ],
        }

    def album_dashboard(self, album_query: str) -> dict | None:
        records = self._find_album_records(album_query)
        if not records:
            return None

        total_words = sum(rec.word_count for rec in records)
        total_lines = sum(rec.line_count for rec in records)
        longest_song = max(records, key=lambda rec: (rec.word_count, rec.line_count, rec.track.lower()))
        shortest_song = min(records, key=lambda rec: (rec.word_count, rec.line_count, rec.track.lower()))
        top_words = self.top_words_for_album(album_query, limit=10)
        top_phrases = self.top_phrases_for_album(album_query, limit=10)

        return {
            "album": records[0].album_family,
            "song_count": len(records),
            "total_words": total_words,
            "total_lines": total_lines,
            "average_words_per_song": round(total_words / len(records), 1),
            "average_lines_per_song": round(total_lines / len(records), 1),
            "longest_song": {
                "track": longest_song.track,
                "words": longest_song.word_count,
                "lines": longest_song.line_count,
            },
            "shortest_song": {
                "track": shortest_song.track,
                "words": shortest_song.word_count,
                "lines": shortest_song.line_count,
            },
            "top_words": top_words,
            "top_phrases": top_phrases,
        }

    def _find_album_records(self, album_query: str) -> list[SongRecord]:
        target = normalize_slug(album_query)
        if not target:
            return []

        canonical = self._album_slug_index.get(target)
        if canonical:
            return self._records_by_album.get(canonical, [])

        for slug, canonical_name in self._album_slug_index.items():
            if target in slug or slug in target:
                return self._records_by_album.get(canonical_name, [])

        candidates = get_close_matches(target, list(self._album_slug_index.keys()), n=1, cutoff=0.8)
        if candidates:
            canonical_name = self._album_slug_index[candidates[0]]
            return self._records_by_album.get(canonical_name, [])
        return []

    def _find_song_records(self, track_query: str) -> list[SongRecord]:
        target = normalize_slug(track_query)
        if not target:
            return []
        exact_matches = [record for record in self.records if normalize_slug(record.track) == target]
        if exact_matches:
            return exact_matches
        candidates = get_close_matches(target, [normalize_slug(record.track) for record in self.records], n=1, cutoff=0.7)
        if not candidates:
            return []
        match_slug = candidates[0]
        return [record for record in self.records if normalize_slug(record.track) == match_slug]

    def song_ranking(self, metric: str = "word_count", limit: int = 10) -> list[SongRecord]:
        if metric == "line_count":
            key = lambda rec: (rec.line_count, rec.word_count, rec.track.lower())
        elif metric == "char_count":
            key = lambda rec: (rec.char_count, rec.word_count, rec.track.lower())
        else:
            key = lambda rec: (rec.word_count, rec.line_count, rec.track.lower())
        return sorted(self.records, key=key, reverse=True)[:limit]

    def album_summary(self, album_name: str) -> dict | None:
        album = self._records_by_album.get(album_name)
        if not album:
            return None

        total_words = sum(rec.word_count for rec in album)
        total_lines = sum(rec.line_count for rec in album)
        longest_song = max(album, key=lambda rec: (rec.word_count, rec.line_count, rec.track.lower()))
        shortest_song = min(album, key=lambda rec: (rec.word_count, rec.line_count, rec.track.lower()))

        return {
            "album": album_name,
            "song_count": len(album),
            "total_words": total_words,
            "total_lines": total_lines,
            "longest_song": {
                "track": longest_song.track,
                "words": longest_song.word_count,
                "lines": longest_song.line_count,
            },
            "shortest_song": {
                "track": shortest_song.track,
                "words": shortest_song.word_count,
                "lines": shortest_song.line_count,
            },
        }

    def album_rankings(self, metric: str = "total_words", limit: int = 10) -> list[dict]:
        summaries = []
        for album_name, records in self._records_by_album.items():
            total_words = sum(rec.word_count for rec in records)
            total_lines = sum(rec.line_count for rec in records)
            longest_song = max(records, key=lambda rec: (rec.word_count, rec.line_count, rec.track.lower()))
            summaries.append(
                {
                    "album": album_name,
                    "song_count": len(records),
                    "total_words": total_words,
                    "total_lines": total_lines,
                    "longest_song": longest_song.track,
                    "longest_song_words": longest_song.word_count,
                }
            )

        if metric == "song_count":
            key = lambda row: (row["song_count"], row["total_words"], row["album"].lower())
        elif metric == "total_lines":
            key = lambda row: (row["total_lines"], row["total_words"], row["album"].lower())
        else:
            key = lambda row: (row["total_words"], row["song_count"], row["album"].lower())

        return sorted(summaries, key=key, reverse=True)[:limit]

    def route_query(self, query: str) -> str:
        q = query.lower().strip()
        if not q:
            return "empty"

        if any(
            phrase in q
            for phrase in [
                "dashboard",
                "overview",
                "summary for",
                "summary of",
                "tell me about the album",
                "album stats",
            ]
        ):
            return "dashboard"

        if any(
            phrase in q
            for phrase in [
                "top words",
                "most common words",
                "most repeated words",
                "repeated words",
                "top phrases",
                "most common phrases",
                "phrase frequency",
                "word frequency",
                "appears most",
                "appears the most",
                "repeat",
                "repeats",
                "repeated",
            ]
        ):
            return "frequency"

        if any(
            phrase in q
            for phrase in [
                "longest song",
                "shortest song",
                "most words",
                "fewest words",
                "song length",
                "album length",
                "which song is longest",
                "which album is longest",
            ]
        ):
            return "stats"

        if any(
            phrase in q
            for phrase in [
                "which album",
                "album-wise",
                "album wise",
                "per album",
                "on each album",
                "by album",
            ]
        ):
            return "album"

        if any(
            phrase in q
            for phrase in [
                "mentions",
                "mention",
                "contains",
                "contain",
                "says",
                "say",
                "has",
                "have",
                "includes",
                "include",
                "find the lyric",
                "find lyrics",
                "which song",
            ]
        ):
            return "phrase"

        if any(
            phrase in q
            for phrase in [
                "about",
                "theme",
                "themes",
                "meaning",
                "interpret",
                "compare",
                "similar",
                "vibe",
                "lore",
                "analyze",
                "analysis",
                "what does",
            ]
        ):
            return "semantic"

        return "semantic"

    def _strip_query_prefix(self, query: str) -> str:
        q = query.strip(" ?!.")
        q = re.sub(
            r"(?i)^(which|what)\s+(song|track|album|albums)\s+(mentions?|mention|contains?|contain|says?|say|has|have|includes?|include|features?)\s+",
            "",
            q,
        )
        q = re.sub(r"(?i)^(which|what)\s+(song|track|album|albums)\s+(is|are)\s+", "", q)
        q = re.sub(
            r"(?i)^(which|what)\s+(song|track|album|albums)\s+(mentions?|mention|contains?|contain|says?|say|has|have|includes?|include|features?)\s+",
            "",
            q,
        )
        q = re.sub(r"(?i)\s+(the\s+)?most$", "", q)
        q = re.sub(r"(?i)\s+by\s+album$", "", q)
        tokens = [token for token in q.split() if token]
        noise = {
            "the",
            "a",
            "an",
            "word",
            "words",
            "lyric",
            "lyrics",
            "line",
            "lines",
            "phrase",
            "phrases",
            "song",
            "track",
            "album",
            "albums",
            "mention",
            "mentions",
            "contains",
            "contain",
            "says",
            "say",
            "has",
            "have",
            "includes",
            "include",
            "features",
            "most",
            "more",
            "often",
        }
        while tokens and tokens[0].lower() in noise:
            tokens.pop(0)
        while tokens and tokens[-1].lower() in noise:
            tokens.pop()
        return " ".join(tokens).strip(" ?!.")

    def answer(self, query: str, rag_chain=None) -> dict:
        route = self.route_query(query)

        if route == "dashboard":
            answer = self._answer_dashboard(query)
            return {"route": route, "answer": answer}

        if route == "frequency":
            answer = self._answer_frequency(query)
            return {"route": route, "answer": answer}

        if route == "stats":
            return {"route": route, "answer": self._answer_stats(query)}

        if route == "album":
            return {"route": route, "answer": self._answer_album(query)}

        if route == "phrase":
            answer = self._answer_phrase(query)
            if answer:
                return {"route": route, "answer": answer}

        if rag_chain is not None:
            response = rag_chain.invoke({"input": query})
            return {
                "route": "semantic",
                "answer": response["answer"],
                "sources": response.get("context", []),
            }

        return {"route": "semantic", "answer": "I don't know."}

    def _answer_dashboard(self, query: str) -> str:
        q = query.lower()

        if any(word in q for word in ["corpus", "all albums", "overall", "project"]):
            dash = self.corpus_dashboard()
            albums = "; ".join(
                f'{row["album"]} ({row["song_count"]} songs, {row["total_words"]} words)'
                for row in dash["top_albums_by_words"]
            )
            longest = dash["longest_songs"][0]
            return (
                f'This corpus has {dash["song_count"]} songs across {dash["album_count"]} album groupings. '
                f'Top albums by lyric volume: {albums}. '
                f'The longest song is "{longest["track"]}" on {longest["album"]} with {longest["words"]} words.'
            )

        album_query = self._extract_album_query(query)
        if album_query:
            dashboard = self.album_dashboard(album_query)
            if dashboard:
                top_words = ", ".join(f'{row["word"]} ({row["count"]})' for row in dashboard["top_words"][:5])
                top_phrases = ", ".join(f'"{row["phrase"]}" ({row["count"]})' for row in dashboard["top_phrases"][:5])
                return (
                    f'{dashboard["album"]} has {dashboard["song_count"]} songs, {dashboard["total_words"]} words, '
                    f'and {dashboard["total_lines"]} lines. '
                    f'Average per song: {dashboard["average_words_per_song"]} words and {dashboard["average_lines_per_song"]} lines. '
                    f'Longest song: "{dashboard["longest_song"]["track"]}" ({dashboard["longest_song"]["words"]} words). '
                    f'Top words: {top_words}. '
                    f'Top repeated phrases: {top_phrases}.'
                )

        dash = self.corpus_dashboard()
        albums = "; ".join(
            f'{row["album"]} ({row["song_count"]} songs, {row["total_words"]} words)'
            for row in dash["top_albums_by_words"]
        )
        return (
            f'This corpus has {dash["song_count"]} songs across {dash["album_count"]} album groupings. '
            f'Top albums by lyric volume: {albums}.'
        )

    def _answer_frequency(self, query: str) -> str:
        q = query.lower()
        target = self._extract_target_term(query)
        album_query = self._extract_album_query(query)

        if album_query and any(word in q for word in ["word", "words"]) and any(
            phrase in q for phrase in ["appears most", "most common", "most repeated", "most often"]
        ):
            top_words = self.top_words_for_album(album_query)
            if top_words:
                rows = ", ".join(f'{row["word"]} ({row["count"]})' for row in top_words[:10])
                dash = self.album_dashboard(album_query)
                album_name = dash["album"] if dash else clean_name(album_query)
                return f'Top words in {album_name}: {rows}.'

        if album_query and any(
            phrase in q
            for phrase in [
                "top words",
                "most common words",
                "most repeated words",
                "word frequency",
            ]
        ):
            top_words = self.top_words_for_album(album_query)
            if not top_words:
                dashboard = self.album_dashboard(album_query)
                if not dashboard:
                    return f'I couldn\'t find an album matching "{album_query}".'
                return f'{dashboard["album"]} does not have enough usable lyric text to build a word table.'
            rows = ", ".join(f'{row["word"]} ({row["count"]})' for row in top_words[:10])
            dash = self.album_dashboard(album_query)
            album_name = dash["album"] if dash else clean_name(album_query)
            return f'Top words in {album_name}: {rows}.'

        if album_query and any(
            phrase in q
            for phrase in [
                "top phrases",
                "most common phrases",
                "phrase frequency",
            ]
        ):
            top_phrases = self.top_phrases_for_album(album_query)
            if not top_phrases:
                dashboard = self.album_dashboard(album_query)
                if not dashboard:
                    return f'I couldn\'t find an album matching "{album_query}".'
                return f'{dashboard["album"]} does not have enough repeated phrases to summarize.'
            rows = ", ".join(f'"{row["phrase"]}" ({row["count"]})' for row in top_phrases[:10])
            dash = self.album_dashboard(album_query)
            album_name = dash["album"] if dash else clean_name(album_query)
            return f'Top repeated phrases in {album_name}: {rows}.'

        if not target:
            if album_query:
                dashboard = self.album_dashboard(album_query)
                if dashboard:
                    top_words = ", ".join(f'{row["word"]} ({row["count"]})' for row in dashboard["top_words"][:5])
                    return f'{dashboard["album"]} top words: {top_words}.'
            return "Tell me the word, phrase, song, or album you want frequency info for."

        if album_query and "song" not in q:
            top_words = self.word_frequency_by_album(target)
            if not top_words:
                dashboard = self.album_dashboard(album_query)
                if not dashboard:
                    return f'I couldn\'t find an album matching "{album_query}".'
                return f'{dashboard["album"]} does not appear to mention "{target}" much in the indexed corpus.'
            top = top_words[0]
            return f'"{target}" appears most often in {top["album"]} with {top["count"]} occurrences.'

        if "phrase" in q or "mentions" in q or "song" in q:
            song_hits = self.phrase_counts_by_song(target)
            if not song_hits:
                return f'I couldn\'t find "{target}" in any indexed song.'
            top = song_hits[0]
            return f'"{target}" appears most often in "{top.track}" on {top.album_family} ({top.count} matches).'

        word_hits = self.word_frequency_by_song(target)
        if word_hits:
            top = word_hits[0]
            return f'"{target}" appears most often in "{top["track"]}" on {top["album"]} ({top["count"]} matches).'

        return f'I couldn\'t find "{target}" in the indexed corpus.'

    def _extract_target_term(self, query: str) -> str:
        q = query.strip(" ?!.")
        q = re.sub(
            r"(?i)^(?:what|which|who|where|when|how)\s+(?:are|is|were|was|do|does)?\s*(?:the\s+)?(?:top|most common|most repeated|repeated|frequent|frequency)\s+(?:words?|phrases?)\s+(?:in|on|for|within|across)\s+",
            "",
            q,
        )
        q = re.sub(
            r"(?i)^(?:what|which|who|where|when|how)\s+(?:song|track|album|albums|word|words|phrase|phrases|lyric|lyrics)\s+(?:mentions?|mention|contains?|contain|says?|say|has|have|includes?|include|features?|repeats?|repeat|appears?)\s+",
            "",
            q,
        )
        q = re.sub(
            r"(?i)^(?:what|which|who|where|when|how)\s+(?:word|words|phrase|phrases|lyric|lyrics)\s+(?:appears?|is|are)\s+(?:the\s+)?(?:most|most often)\s+(?:in|on|for|within|across)\s+",
            "",
            q,
        )
        q = re.sub(r"(?i)^(what|which)\s+", "", q)
        q = re.sub(
            r"(?i)^(song|album|albums|track|word|words|phrase|phrases|lyrics?|lyric)\s+",
            "",
            q,
        )
        q = re.sub(
            r"(?i)\s+(mentions?|mention|contains?|contain|says?|say|has|have|includes?|include|features?|repeats?|repeat|appears?)\s*$",
            "",
            q,
        )
        q = re.sub(r"(?i)\s+(the\s+)?most\s*$", "", q)
        q = re.sub(r"(?i)\s+(in\s+the\s+corpus|in\s+this\s+corpus|overall)\s*$", "", q)
        q = q.strip(" ?!.")
        return q

    def _extract_album_query(self, query: str) -> str:
        q = query.strip(" ?!.")
        patterns = [
            r"(?i)^(?:what|which|give me|show me|tell me)\s+(?:an?\s+)?(?:album\s+)?(?:dashboard|overview|summary)\s+(?:for|of|on|about)?\s*([a-z0-9' ]+?)\s*$",
            r"(?i)\b(?:on|in|for|within|across)\s+([a-z0-9' ]+?)(?:\s+(?:album|era|record|project))?\s*$",
            r"(?i)^(?:album|albums)\s+([a-z0-9' ]+)\s*$",
            r"(?i)\b([a-z0-9' ]+?)\s+(?:album|era|record|project)\s*$",
        ]
        for pattern in patterns:
            match = re.search(pattern, q)
            if match:
                candidate = match.group(1).strip()
                if candidate:
                    return candidate
        return ""

    def _answer_phrase(self, query: str) -> str:
        target = self._strip_query_prefix(query)
        if not target:
            return ""

        exact = self.exact_phrase_search(target)
        if not exact:
            exact = self.fuzzy_phrase_search(target)

        if not exact:
            return f'I couldn\'t find a lyric match for "{target}".'

        top = exact[0]
        lines = "; ".join(top.matched_lines[:2]) if top.matched_lines else "no exact line snippet available"
        if len(exact) == 1:
            return (
                f'"{target}" appears in "{top.track}" on {top.album_family}. '
                f"Matched lines: {lines}"
            )

        results = ", ".join(f'"{item.track}" ({item.album_family})' for item in exact[:5])
        return f'"{target}" appears in: {results}.'

    def _answer_stats(self, query: str) -> str:
        q = query.lower()
        metric = "word_count"
        if "line" in q:
            metric = "line_count"
        if "character" in q or "char" in q:
            metric = "char_count"

        if "shortest" in q or "fewest" in q:
            if metric == "line_count":
                top = min(self.records, key=lambda rec: (rec.line_count, rec.word_count, rec.track.lower()))
            elif metric == "char_count":
                top = min(self.records, key=lambda rec: (rec.char_count, rec.word_count, rec.track.lower()))
            else:
                top = min(self.records, key=lambda rec: (rec.word_count, rec.line_count, rec.track.lower()))
        else:
            if metric == "line_count":
                top = max(self.records, key=lambda rec: (rec.line_count, rec.word_count, rec.track.lower()))
            elif metric == "char_count":
                top = max(self.records, key=lambda rec: (rec.char_count, rec.word_count, rec.track.lower()))
            else:
                top = max(self.records, key=lambda rec: (rec.word_count, rec.line_count, rec.track.lower()))

        metric_label = "words" if metric == "word_count" else "lines" if metric == "line_count" else "characters"
        if metric == "char_count":
            descriptor = "largest"
        else:
            descriptor = "shortest" if "shortest" in q or "fewest" in q else "longest"
        return f'The {descriptor} song in this corpus is "{top.track}" on {top.album_family} with {getattr(top, metric)} {metric_label}.'

    def _answer_album(self, query: str) -> str:
        q = query.lower()
        target = self._strip_query_prefix(query)

        if "most" in q and target:
            counts = self.phrase_counts_by_album(target)
            if not counts:
                return f'I couldn\'t find "{target}" in any album-level grouping.'
            album, count = counts[0]
            return f'The album family that mentions "{target}" the most is {album} with {count} matches.'

        if "longest" in q or "most words" in q or "most lyrics" in q:
            ranking = self.album_rankings(metric="total_words", limit=1)
            top = ranking[0]
            return f'The album family with the most lyric words is {top["album"]} with {top["total_words"]} words across {top["song_count"]} songs.'

        if "most songs" in q or "song count" in q:
            ranking = self.album_rankings(metric="song_count", limit=1)
            top = ranking[0]
            return f'The album family with the most songs in this corpus is {top["album"]} with {top["song_count"]} songs.'

        if target:
            counts = self.phrase_counts_by_album(target)
            if counts:
                top_album, top_count = counts[0]
                return f'"{target}" is most common in {top_album} with {top_count} matches.'

        ranking = self.album_rankings(metric="total_words", limit=5)
        summary = "; ".join(f'{row["album"]} ({row["total_words"]} words)' for row in ranking)
        return f"Top album families by total lyric words: {summary}."
