import numpy as np
import pytest

from noScribe.inference import DiarizationResult, DiarizationSegment, TranscriptionSegment, TranscriptionWord
from noScribe.plugins.local_nemotron.segmentation import NemotronSegmentation, sentence_ends
from noScribe.plugins.local_nemotron.worker import EXTENSION_KEY, encode_probabilities


def transcript(words):
    words = tuple(TranscriptionWord(text, start / 1000, end / 1000)
                  for text, start, end in words)
    return TranscriptionSegment(words[0].start, words[-1].end,
                                ''.join(word.word for word in words), words)


@pytest.mark.parametrize(('first', 'second'), [
    ('Am 30. November treffen wir uns.', 'Ja.'),
    ('Am 30.11. treffen wir uns.', 'Ja.'),
    ('Am 30.11.2026 treffen wir uns.', 'Ja.'),
    ('Der Termin ist am 30.11.', 'Danach fahren wir weiter.'),
    ('Das waren 30.', 'Danach ging es weiter.'),
    ('Dr. Schmidt kommt z. B. morgen.', 'Ja.'),
])
def test_german_sentence_boundaries_keep_dates_and_abbreviations_intact(first, second):
    assert sentence_ends(f'{first} {second}', 'de-DE') == {len(first)}


@pytest.mark.parametrize('period', ['.', ''])
def test_speaker_changes_and_interjections_only_split_at_sentence_boundaries(period):
    segment = transcript([
        (' Eine', 19000, 20200), (' Zeit', 20660, 21160), ('-Stimme', 21160, 21500),
        (' aus', 21500, 21940), (' Berlin', 21940, 22360),
        (' spielt', 26500, 28000), (' heute' + period, 29240, 30000),
        (' Wie', 30120, 30240), (' schön', 30240, 30500), (' hier' + period, 30500, 30920),
        (' Und', 31160, 31360), (' es', 31520, 31620), (' geht' + period, 33180, 33520),
        (' Ja', 33700, 33920), (' es', 33920, 34100), (' geht', 34100, 34240),
        (' weiter' + period, 34240, 34480), (' Also', 34560, 34600),
        (' los', 34600, 34600), (' jetzt', 34600, 34680), (' gleich' + period, 34680, 35800),
        (' Gut' + period, 36200, 36320), (' Okay' + period, 36720, 39600),
    ])
    turns = (
        DiarizationSegment(11830, 23280, 'S00'), DiarizationSegment(21160, 21770, 'S01'),
        DiarizationSegment(26680, 36020, 'S00'), DiarizationSegment(30140, 31240, 'S01'),
        DiarizationSegment(33780, 34750, 'S01'), DiarizationSegment(36180, 36560, 'S01'),
        DiarizationSegment(36650, 39720, 'S00'),
    )
    probabilities = np.zeros((4000, 2), dtype='float32')
    for turn in turns:
        probabilities[turn.start_ms // 10:turn.end_ms // 10, int(turn.label[-1])] = .95
    result = DiarizationResult(turns, {
        EXTENSION_KEY: {'probabilities': encode_probabilities(probabilities, ['S00', 'S01'])},
    })
    passages = NemotronSegmentation(result).passages(segment)
    if not period:
        [passage] = passages
        assert passage.segment is segment
        assert (passage.label, passage.overlapping) == ('S00', False)
        return

    assert [(p.label, p.overlapping) for p in passages] == [
        ('S00', False), ('S01', True), ('S00', False), ('S01', True),
        ('S00', False), ('S01', False), ('S00', False),
    ]
    assert 'Zeit-Stimme' in passages[0].segment.text
    assert passages[1].segment.text == ' Wie schön hier' + period
    assert passages[3].segment.text == ' Ja es geht weiter' + period
    assert passages[4].segment.text.startswith(' Also')
    assert passages[5].segment.text == ' Gut' + period
    assert ''.join(p.segment.text for p in passages) == segment.text
    assert tuple(word for p in passages for word in p.segment.words) == segment.words


@pytest.mark.parametrize(('words', 'turn_start', 'turn_end', 'next_start', 'next_end'), [
    ([(' Es', 3590, 3730), (' klingt', 3730, 3950), (' wunderbar.', 3950, 4410)],
     3600, 4850, 4670, 6990),
    ([(' Das', 7230, 7430), (' ist', 7430, 7570), (' ganz', 7570, 7730), (' fein.', 7730, 7970)],
     7250, 8240, 8050, 9270),
])
def test_whole_whisper_segment_can_be_an_interjection(words, turn_start, turn_end, next_start, next_end):
    turns = (DiarizationSegment(60, 9520, 'S00'), DiarizationSegment(turn_start, turn_end, 'S01'))
    probabilities = np.zeros((1000, 2), dtype='float32')
    probabilities[6:952, 0] = .99
    probabilities[turn_start // 10:turn_end // 10, 1] = .97
    result = DiarizationResult(turns, {
        EXTENSION_KEY: {'probabilities': encode_probabilities(probabilities, ['S00', 'S01'])},
    })
    segmentation = NemotronSegmentation(result)
    segment = transcript(words)
    [aside] = segmentation.passages(segment)
    assert (aside.label, aside.overlapping) == ('S01', True)
    assert aside.segment is segment

    next_segment = transcript([
        (' Und', next_start, next_start + 250), (' weiter.', next_start + 250, next_end),
    ])
    [continuation] = segmentation.passages(next_segment)
    assert (continuation.label, continuation.overlapping) == ('S00', False)
    assert continuation.segment is next_segment


def test_no_word_times_falls_back_to_the_original_segment():
    segment = TranscriptionSegment(0, 3, 'テストです。')
    result = DiarizationResult((DiarizationSegment(0, 3000, 'SPEAKER_00'),))
    [passage] = NemotronSegmentation(result).passages(segment)
    assert passage.label == 'SPEAKER_00'
    assert passage.segment is segment


def test_sentence_boundaries_align_to_whisper_words_in_text_without_spaces():
    segment = transcript([('はい。', 100, 550), ('そう', 600, 900),
                          ('です。', 900, 1100)])
    result = DiarizationResult((DiarizationSegment(0, 550, 'S00'),
                                DiarizationSegment(600, 1200, 'S01')))
    passages = NemotronSegmentation(result).passages(segment)
    assert [(p.segment.text, p.label) for p in passages] == [('はい。', 'S00'), ('そうです。', 'S01')]
