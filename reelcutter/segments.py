"""Stage 3 - sentences and candidate windows.

Turns the word-level transcript into sentences (punctuation and pauses) and
then builds overlapping candidate windows of ``segments.min_len`` ..
``segments.max_len`` seconds that always start at a sentence start and end at
a sentence end. Each candidate stores its time range, text, speech density and
the sentence range it covers.

The functions here are pure (no disk or network access except the optional
``load_candidates`` helper); ``score.py`` owns the cache file and orchestration.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from .config import Config
from .utils import now_iso

#: Characters that end a sentence (English, Arabic and Urdu punctuation).
SENTENCE_END = ".!?…؟۔"
#: Closing characters that may follow sentence punctuation (quotes, brackets).
CLOSERS = "\"'”’»)]}"
#: Arabic comma/semicolon are NOT sentence boundaries (kept for documentation).
SOFT_PUNCT = ",;:،؛"

_WORD_PUNCT_SPACE = re.compile(r"\s+([,.!?;:،؛؟…۔%»”’)\]}])")
_OPEN_SPACE = re.compile(r"([(\[«“‘])\s+")
_MULTI_SPACE = re.compile(r"\s+")


@dataclass
class Sentence:
    """One sentence built from transcript words."""

    start: float
    end: float
    text: str
    words: list[dict[str, Any]] = field(default_factory=list)
    index: int = 0

    @property
    def duration(self) -> float:
        """Length of the sentence in seconds."""
        return round(self.end - self.start, 3)

    @property
    def speech_seconds(self) -> float:
        """Total time covered by the words of the sentence."""
        return sum(max(0.0, float(w["end"]) - float(w["start"])) for w in self.words)

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly representation (words are not stored)."""
        return {
            "index": self.index,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": self.duration,
            "text": self.text,
            "word_count": len(self.words),
            "speech_seconds": round(self.speech_seconds, 3),
        }


@dataclass
class Candidate:
    """A candidate clip window ``[start, end]`` aligned to sentence boundaries."""

    id: str
    start: float
    end: float
    text: str
    sentence_start: int
    sentence_end: int
    speech_seconds: float = 0.0

    @property
    def duration(self) -> float:
        """Length of the window in seconds."""
        return round(self.end - self.start, 3)

    @property
    def speech_density(self) -> float:
        """Fraction of the window covered by speech words (0..1)."""
        if self.duration <= 0:
            return 0.0
        return max(0.0, min(1.0, self.speech_seconds / self.duration))

    def to_dict(self) -> dict[str, Any]:
        """JSON-friendly representation."""
        return {
            "id": self.id,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "duration": self.duration,
            "text": self.text,
            "sentence_start": self.sentence_start,
            "sentence_end": self.sentence_end,
            "sentence_count": self.sentence_end - self.sentence_start + 1,
            "speech_seconds": round(self.speech_seconds, 3),
            "speech_density": round(self.speech_density, 4),
        }


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #
def clean_text(words: Sequence[str]) -> str:
    """Join word strings and fix spacing around punctuation.

    Removes spaces before closing punctuation (``hello , world`` -> ``hello,
    world``) and after opening brackets/quotes. Arabic punctuation is handled
    the same way.
    """
    text = " ".join(str(w).strip() for w in words if w and str(w).strip())
    text = _WORD_PUNCT_SPACE.sub(r"\1", text)
    text = _OPEN_SPACE.sub(r"\1", text)
    return _MULTI_SPACE.sub(" ", text).strip()


def ends_sentence_punctuation(word: str) -> bool:
    """Return True when ``word`` ends with sentence punctuation (ignoring closers).

    Examples: ``"all."``, ``'that?"'``, ``"…"``, ``"؟"``, ``"end.)"``, ``"."``.
    """
    stripped = (word or "").strip().rstrip(CLOSERS)
    if not stripped:
        return False
    return stripped[-1] in SENTENCE_END


# --------------------------------------------------------------------------- #
# Transcript -> words -> sentences
# --------------------------------------------------------------------------- #
def flatten_words(transcript: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Collect word timestamps from a transcript payload.

    Uses ``segment["words"]`` when available. Segments without word timestamps
    are converted into pseudo-words spread evenly across the segment so the rest
    of the pipeline still works with plain segment-level transcripts.
    """
    words: list[dict[str, Any]] = []
    for seg in transcript.get("segments") or []:
        if not isinstance(seg, Mapping):
            continue
        seg_words = [w for w in (seg.get("words") or []) if isinstance(w, Mapping)]
        if seg_words:
            for item in seg_words:
                try:
                    start = float(item["start"])
                    end = float(item["end"])
                    text = str(item.get("word") or "").strip()
                except (KeyError, TypeError, ValueError):
                    continue
                if not text:
                    continue
                words.append({"start": start, "end": max(end, start), "word": text})
            continue
        tokens = str(seg.get("text") or "").split()
        try:
            seg_start = float(seg.get("start"))
            seg_end = float(seg.get("end"))
        except (TypeError, ValueError):
            continue
        if not tokens or seg_end < seg_start:
            continue
        step = (seg_end - seg_start) / len(tokens)
        for i, token in enumerate(tokens):
            words.append(
                {
                    "start": round(seg_start + i * step, 3),
                    "end": round(seg_start + (i + 1) * step, 3),
                    "word": token,
                }
            )
    words.sort(key=lambda w: (w["start"], w["end"]))
    return words


def _sentence_from_words(words: Sequence[dict[str, Any]]) -> Sentence:
    """Build a :class:`Sentence` from a non-empty list of word dicts."""
    ws = [dict(w) for w in words]
    return Sentence(
        start=round(float(ws[0]["start"]), 3),
        end=round(float(ws[-1]["end"]), 3),
        text=clean_text([w["word"] for w in ws]),
        words=ws,
    )


def build_sentences(words: Sequence[Mapping[str, Any]], pause_threshold: float = 0.7) -> list[Sentence]:
    """Merge words into sentences using punctuation and pauses.

    A sentence ends after a word that carries sentence-ending punctuation
    (``.``, ``!``, ``?``, ``…``, ``؟``, ``۔``) or when the pause before the next
    word is at least ``pause_threshold`` seconds. The last sentence is always
    closed at the end of the words list.
    """
    clean_words = [
        {"start": float(w["start"]), "end": max(float(w["end"]), float(w["start"])), "word": str(w["word"])}
        for w in words
        if str(w.get("word") or "").strip()
    ]
    sentences: list[Sentence] = []
    current: list[dict[str, Any]] = []
    total = len(clean_words)
    for i, word in enumerate(clean_words):
        current.append(word)
        boundary = ends_sentence_punctuation(word["word"])
        if not boundary and i + 1 < total:
            gap = clean_words[i + 1]["start"] - word["end"]
            boundary = gap >= float(pause_threshold)
        if boundary or i == total - 1:
            if current:
                sentences.append(_sentence_from_words(current))
            current = []
    return _reindex(sentences)


def _reindex(sentences: Sequence[Sentence]) -> list[Sentence]:
    """Assign sequential ``index`` values to sentences."""
    result: list[Sentence] = []
    for number, sentence in enumerate(sentences):
        sentence.index = number
        result.append(sentence)
    return result


def split_long_sentences(sentences: Sequence[Sentence], max_len: float) -> list[Sentence]:
    """Split sentences longer than ``max_len`` seconds at their best inner break.

    Prefers a real pause (>= 0.25 s) near the middle; falls back to the most
    balanced split when the sentence has no usable pause. This guarantees that
    long unpunctuated Whisper segments still allow windows inside ``max_len``.
    """
    max_len = float(max_len)
    result: list[Sentence] = []
    for sentence in sentences:
        result.extend(_split_one(sentence, max_len))
    return _reindex(result)


def _split_one(sentence: Sentence, max_len: float) -> list[Sentence]:
    """Recursively split a single sentence until it fits ``max_len``."""
    words = sentence.words
    if sentence.duration <= max_len or len(words) < 2:
        return [sentence]
    first_start = float(words[0]["start"])
    last_end = float(words[-1]["end"])
    mid_time = (first_start + last_end) / 2.0
    best_i: int | None = None
    best_key: tuple[int, float] | None = None
    for i in range(1, len(words)):
        left_dur = float(words[i - 1]["end"]) - first_start
        right_dur = last_end - float(words[i]["start"])
        if left_dur > max_len or right_dur > max_len:
            continue
        gap = max(0.0, float(words[i]["start"]) - float(words[i - 1]["end"]))
        if gap >= 0.25:
            key = (1, gap)
        else:
            split_time = (float(words[i - 1]["end"]) + float(words[i]["start"])) / 2.0
            key = (0, -abs(split_time - mid_time))
        if best_key is None or key > best_key:
            best_key, best_i = key, i
    if best_i is None:
        best_i = len(words) // 2
    left = _sentence_from_words(words[:best_i])
    right = _sentence_from_words(words[best_i:])
    return _split_one(left, max_len) + _split_one(right, max_len)


# --------------------------------------------------------------------------- #
# Sentences -> candidate windows
# --------------------------------------------------------------------------- #
def build_candidates(
    sentences: Sequence[Sentence],
    *,
    min_len: float = 30.0,
    max_len: float = 90.0,
    stride: float = 10.0,
    target_len: float | None = None,
) -> list[Candidate]:
    """Build overlapping candidate windows aligned to sentence boundaries.

    Starting at sentence ``i``, the window ends at the sentence end closest to
    ``start + target_len`` among all ends inside ``[start + min_len, start +
    max_len]``. The next window starts at the first sentence starting at least
    ``stride`` seconds after the previous start. Windows that cannot reach
    ``min_len`` (e.g. the tail of the video) are skipped.
    """
    if not sentences:
        return []
    min_len = float(min_len)
    max_len = max(float(max_len), min_len)
    stride = float(stride)
    if target_len is None:
        target = (min_len + max_len) / 2.0
    else:
        target = float(target_len)
    target = min(max(target, min_len), max_len)

    starts = [s.start for s in sentences]
    candidates: list[Candidate] = []
    cursor: float | None = None
    i = 0
    n = len(sentences)
    while i < n:
        if cursor is not None:
            i = bisect.bisect_left(starts, cursor - 1e-6, lo=i)
            if i >= n:
                break
        start = sentences[i].start
        best_j: int | None = None
        best_dist: float | None = None
        for j in range(i, n):
            end = sentences[j].end
            length = end - start
            if length > max_len + 1e-9:
                break
            if length < min_len - 1e-9:
                continue
            dist = abs(end - (start + target))
            if best_dist is None or dist < best_dist - 1e-9:
                best_dist = dist
                best_j = j
        if best_j is not None:
            chosen = sentences[i : best_j + 1]
            end = sentences[best_j].end
            duration = end - start
            speech = sum(s.speech_seconds for s in chosen)
            candidates.append(
                Candidate(
                    id=f"c{len(candidates) + 1:03d}",
                    start=round(start, 3),
                    end=round(end, 3),
                    text=clean_text([s.text for s in chosen]),
                    sentence_start=i,
                    sentence_end=best_j,
                    speech_seconds=min(speech, duration),
                )
            )
            cursor = start + max(stride, 1e-3)
        i += 1
    return candidates


# --------------------------------------------------------------------------- #
# Config-driven payload (candidates.json)
# --------------------------------------------------------------------------- #
def candidate_settings(cfg: Config) -> dict[str, float]:
    """Return the ``segments.*`` settings that affect candidate generation."""
    return {
        "min_len": float(cfg.get("segments.min_len", 30)),
        "max_len": float(cfg.get("segments.max_len", 90)),
        "target_len": float(cfg.get("segments.target_len", 60)),
        "stride": float(cfg.get("segments.stride", 10)),
        "pause_threshold": float(cfg.get("segments.pause_threshold", 0.7)),
    }


def candidates_path(work_dir: Path) -> Path:
    """Path of ``candidates.json`` inside a work directory."""
    return Path(work_dir) / "candidates.json"


def build_candidates_payload(
    transcript: Mapping[str, Any],
    cfg: Config,
    *,
    video_id: str | None = None,
) -> dict[str, Any]:
    """Build the full ``candidates.json`` payload from a transcript.

    Steps: flatten words -> sentences (punctuation + pauses) -> split sentences
    longer than ``max_len`` -> candidate windows.

    Raises:
        ValueError: If the transcript has no usable words.
    """
    settings = candidate_settings(cfg)
    words = flatten_words(transcript)
    if not words:
        raise ValueError("The transcript contains no words.")
    sentences = split_long_sentences(
        build_sentences(words, pause_threshold=settings["pause_threshold"]),
        settings["max_len"],
    )
    candidates = build_candidates(
        sentences,
        min_len=settings["min_len"],
        max_len=settings["max_len"],
        stride=settings["stride"],
        target_len=settings["target_len"],
    )
    speech_start = round(min(s.start for s in sentences), 3)
    speech_end = round(max(s.end for s in sentences), 3)
    return {
        "video_id": video_id or transcript.get("video_id"),
        "created_at": now_iso(),
        "language": transcript.get("language"),
        "transcript_created_at": transcript.get("created_at"),
        "settings": settings,
        "stats": {
            "word_count": len(words),
            "sentence_count": len(sentences),
            "candidate_count": len(candidates),
            "speech_start": speech_start,
            "speech_end": speech_end,
            "speech_span": round(speech_end - speech_start, 3),
        },
        "sentences": [s.to_dict() for s in sentences],
        "candidates": [c.to_dict() for c in candidates],
    }
