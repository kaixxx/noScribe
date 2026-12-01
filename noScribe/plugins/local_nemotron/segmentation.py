"""Use Nemotron turns and Whisper word times to assign text before writing it."""

from bisect import bisect_left
from dataclasses import dataclass, replace
from itertools import accumulate
import math

from ...inference import TranscriptionSegment
from .worker import EXTENSION_KEY, decode_probabilities


ALIGNMENT_MS = 300
CONTEXT_MS = 250
MIN_TURN_MS = 100
MIN_TURN_COVERAGE = 0.8
MIN_INTERJECTION_FIT = 0.60
MIN_ACTIVITY_RISE = 0.25
WORD_JOINERS = ('-', '‐', '‑', "'", '’')
SENTENCE_ENDINGS = ('.', '!', '?', '…', '。', '！', '？')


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

    def boundary(self, time_ms):
        """Find a nearby inter-word boundary, favouring a short gap in word times."""
        best = None
        for i in range(1, len(self.starts)):
            left = self.segment.words[i - 1].word.rstrip()
            right = self.segment.words[i].word
            if (self.ends[i - 1] <= self.starts[i - 1]
                    or left.endswith(WORD_JOINERS) or right.startswith(WORD_JOINERS)
                    or not 0 < self.offsets[i] < len(self.segment.text)):
                continue
            left_ms, right_ms = self.ends[i - 1], self.starts[i]
            gap = max(0, right_ms - left_ms)
            distance = (max(0, left_ms - time_ms, time_ms - right_ms) if gap
                        else abs((left_ms + right_ms) / 2 - time_ms))
            if distance <= ALIGNMENT_MS:
                # Word times can trail a speaker turn. A nearby gap can be a better
                # alignment than a boundary which joins two contiguous words.
                sentence_end = left.rstrip('”»\'")]').endswith(SENTENCE_ENDINGS)
                candidate = (distance - 2 * min(gap, 180) - 180 * sentence_end, distance, i)
                if best is None or candidate < best:
                    best = candidate
        return best[2] if best else None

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
        start, end = span(segment)
        turns = self.nearby(start - ALIGNMENT_MS, end + ALIGNMENT_MS)
        words = WordSpans.from_segment(segment)
        if words is None:
            turn = self.assignment(start, end, turns)
            overlap = (turn is not None
                       and intersection(start, end, turn) >= MIN_TURN_COVERAGE * (end - start)
                       and any(holds_floor(other, turn) for other in turns))
            return [Passage(segment, turn.label if turn else '', overlap)]

        # A contained voice can be an interjection. Exclude it from the main
        # speaker changes and propose its two boundaries together.
        interjections = []
        main = []
        for turn in turns:
            holder = next((other for other in main if holds_floor(other, turn)), None)
            if holder is None:
                main.append(turn)
            else:
                interjections.append((turn, holder))

        cuts = {0, len(words.starts)}
        for previous, following in zip(main, main[1:]):
            if previous.label != following.label:
                cut = words.boundary((previous.end_ms + following.start_ms) / 2)
                if cut is not None:
                    cuts.add(cut)

        asides = {}
        for turn, holder in interjections:
            first = words.boundary(turn.start_ms)
            last = words.boundary(turn.end_ms)
            if first is None or last is None or first >= last:
                continue
            left, right = words.starts[first], words.ends[last - 1]
            if any(first < cut < last for cut in cuts) or not self._fits_interjection(turn, left, right):
                continue
            if intersection(left, right, holder) <= 0 or any(
                first < stop and last > begin for begin, stop in asides
            ):
                continue
            asides[first, last] = turn.label
            cuts.update((first, last))

        # Whisper can already have isolated the interjection as a whole segment.
        # In that case the existing boundaries need no nearby internal word cuts.
        if len(cuts) == 2 and interjections:
            turn = self.assignment(start, end, turns)
            if (turn is not None and any(turn == aside for aside, _ in interjections)
                    and intersection(start, end, turn) >= MIN_TURN_COVERAGE * (end - start)
                    and self._fits_interjection(turn, start, end)):
                return [Passage(segment, turn.label, overlapping=True)]

        result = []
        ordered = sorted(cuts)
        for first, last in zip(ordered, ordered[1:]):
            piece = words.slice(first, last) if len(ordered) > 2 else segment
            label = asides.get((first, last))
            if label is not None:
                result.append(Passage(piece, label, overlapping=True))
                continue
            turn = self.assignment(*span(piece), main)
            result.append(Passage(piece, turn.label if turn else ''))
        return result
