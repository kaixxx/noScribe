"""Split Whisper segments at sentence boundaries and assign each to a speaker."""

from bisect import bisect_left
from dataclasses import dataclass, replace
from itertools import accumulate
import math
import re

from uniseg.sentencebreak import sentence_boundaries

from ...inference import TranscriptionSegment
from .worker import EXTENSION_KEY, decode_probabilities


CONTEXT_MS = 250
MIN_TURN_MS = 100
MIN_TURN_COVERAGE = 0.8
MIN_INTERJECTION_FIT = 0.60
MIN_ACTIVITY_RISE = 0.25

# These forms also occur when Whisper is set to detect the language itself.
ABBREVIATIONS = re.compile(
    r"(?<!\w)(?:(?:Dr|Dra|Prof|Mr|Mrs|Ms|Mme|Mlle|Sr|Sra|Srta|Hr|Fr)\.(?=\s+[^\W\d_])"
    r"|(?:z\.\s*b|d\.\s*h|u\.\s*[aäu]|p\.\s*ej)\.)(?!\w)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Passage:
    segment: TranscriptionSegment
    label: str = ''
    overlapping: bool = False


def intersection(start, end, turn):
    return max(0, min(end, turn.end_ms) - max(start, turn.start_ms))


def span(segment):
    return round(segment.start * 1000), round(segment.end * 1000)


def holds_floor(other, turn):
    return (other.label != turn.label
            and other.start_ms <= turn.start_ms - CONTEXT_MS
            and other.end_ms >= turn.end_ms + CONTEXT_MS)


def sentence_ends(text):
    """Return internal sentence ends, measured before trailing whitespace."""
    abbreviation_ends = {
        match.start() + index + 1
        for match in ABBREVIATIONS.finditer(text)
        for index, character in enumerate(match.group())
        if character == '.'
    }
    return {
        end for end in (
            len(text[:offset].rstrip()) for offset in sentence_boundaries(text)
            if 0 < offset < len(text)
        )
        if end > 0 and end not in abbreviation_ends
    }


class WordSpans:
    """Keep offsets into the original text so joining the passages is lossless."""

    def __init__(self, segment, starts, ends, offsets):
        self.segment = segment
        self.starts = starts
        self.ends = ends
        self.offsets = offsets

    @classmethod
    def from_segment(cls, segment):
        words = segment.words
        if len(words) < 2:
            return None
        times = [(word.start, word.end) for word in words]
        if any(start is None or end is None or not math.isfinite(start)
               or not math.isfinite(end) or start > end
               for start, end in times):
            return None
        starts = [round(start * 1000) for start, _ in times]
        ends = [round(end * 1000) for _, end in times]
        if starts != sorted(starts) or ends != sorted(ends) or starts[0] >= ends[-1]:
            return None
        tokens = [word.word for word in words]
        joined = ''.join(tokens)
        if joined.strip() != segment.text.strip():
            return None
        prefix_shift = (len(segment.text) - len(segment.text.lstrip())
                        - len(joined) + len(joined.lstrip()))
        offsets = [0, *(n + prefix_shift for n in accumulate(map(len, tokens[:-1]))),
                   len(segment.text)]
        return cls(segment, starts, ends, offsets)

    def sentences(self):
        text = self.segment.text
        ends = sentence_ends(text)
        first = 0
        for i, offset in enumerate(self.offsets[1:-1], start=1):
            if not 0 < offset < len(text):
                continue
            # Unicode boundaries include the inter-sentence whitespace. Whisper
            # can attach that whitespace to the next word. Match both positions.
            end = len(text[:offset].rstrip())
            if (end in ends and self.ends[i - 1] > self.starts[first]
                    and self.ends[-1] > self.starts[i]):
                yield self.slice(first, i)
                ends.remove(end)
                first = i
        yield self.slice(first, len(self.starts)) if first else self.segment

    def slice(self, first, last):
        segment = self.segment
        return replace(segment, start=self.starts[first] / 1000, end=self.ends[last - 1] / 1000,
                       text=segment.text[self.offsets[first]:self.offsets[last]],
                       words=segment.words[first:last])


class NemotronSegmentation:
    def __init__(self, result):
        self.turns = sorted(
            (turn for turn in result if turn.end_ms - turn.start_ms >= MIN_TURN_MS),
            key=lambda turn: (turn.start_ms, -turn.end_ms),
        )
        self.ends = list(accumulate((turn.end_ms for turn in self.turns), max))
        extensions = getattr(result, 'extensions', {})
        data = (extensions.get(EXTENSION_KEY) or {}).get('probabilities')
        self.rows = decode_probabilities(data) if data else None
        self.columns = {label: i for i, label in enumerate(data['columns'])} if data else {}
        self.frame_ms = data['frame_s'] * 1000 if data else 0

    def nearby(self, start, end):
        turns = []
        for i in range(bisect_left(self.ends, start), len(self.turns)):
            turn = self.turns[i]
            if turn.start_ms >= end:
                break
            if turn.end_ms > start:
                turns.append(turn)
        return turns

    def activity(self, label, start, end):
        column = self.columns.get(label)
        if column is None or end <= start:
            return None
        first = max(0, round(start / self.frame_ms))
        last = round(end / self.frame_ms)
        if last <= first:
            return None
        rows = self.rows[first:last, column]
        return float(rows.mean(dtype='float32')) if len(rows) else None

    def assignment(self, start, end, turns):
        """Prefer the shorter turn when two turns cover most of a passage."""
        scores = [(intersection(start, end, turn), turn) for turn in turns]
        scores = [(inside, turn) for inside, turn in scores if inside]
        if not scores:
            return None
        strong = [(inside, turn) for inside, turn in scores
                  if inside >= MIN_TURN_COVERAGE * (end - start)]
        if strong:
            return min(strong, key=lambda pair: (pair[1].end_ms - pair[1].start_ms, -pair[0]))[1]
        inside, best = max(scores, key=lambda pair: pair[0])
        close = [(count, turn) for count, turn in scores if count >= 0.9 * inside]
        if len(close) > 1:
            return max(close, key=lambda pair: (
                self.activity(pair[1].label, start, end) or 0, pair[0],
            ))[1]
        return best

    def _fits_interjection(self, turn, start, end):
        union = max(end, turn.end_ms) - min(start, turn.start_ms)
        if intersection(start, end, turn) < MIN_INTERJECTION_FIT * union:
            return False
        during = self.activity(turn.label, start, end)
        left = min(start, turn.start_ms)
        right = max(end, turn.end_ms)
        neighbours = [score for score in (
            self.activity(turn.label, left - CONTEXT_MS, left),
            self.activity(turn.label, right, right + CONTEXT_MS),
        ) if score is not None]
        return during is None or not neighbours or during - max(neighbours) >= MIN_ACTIVITY_RISE

    def passages(self, segment):
        words = WordSpans.from_segment(segment)
        sentences = words.sentences() if words is not None else (segment,)
        return [self._assign_sentence(sentence) for sentence in sentences]

    def _assign_sentence(self, segment):
        start, end = span(segment)
        turns = self.nearby(start, end)
        candidates = []
        interjections = []
        for turn in turns:
            if not any(holds_floor(other, turn) for other in turns):
                candidates.append(turn)
            elif (intersection(start, end, turn) >= MIN_TURN_COVERAGE * (end - start)
                  and self._fits_interjection(turn, start, end)):
                # With two voices active, require the short turn to fit the
                # entire sentence before it may outrank the ongoing speaker.
                candidates.append(turn)
                interjections.append(turn)

        turn = self.assignment(start, end, candidates)
        return Passage(segment, turn.label if turn else '', turn in interjections)
