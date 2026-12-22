from noScribe.plugins.local_crispasr.boundaries import commit_prefix
from noScribe.plugins.local_crispasr.runtime import RATE


def part(tokens):
    words = [dict(word=text, start=start, end=end, prob=None)
             for text, start, end in tokens]
    return dict(text="".join(w["word"] for w in words),
                start=words[0]["start"], end=words[-1]["end"], words=words)


def test_withholds_hallucinated_sentence_end_and_context_margin():
    parts = [part([
        ("Das stimmt.", 100, 101),
        (" Sie haben Ressentiments", 130, 140),
        (" vor einer Zeit.", 165, 172),
        (" Fünf D-Mark.", 174, 178),
    ])]
    retained, sample, reason = commit_prefix(parts, 0, 180 * RATE, False, False, "de")
    assert "".join(p["text"] for p in retained) == "Das stimmt."
    assert sample == 101 * RATE
    assert reason is None


def test_internal_model_segment_end_does_not_count_as_sentence():
    parts = [part([("Ein Satz.", 20, 21), (" In Berlin,", 100, 110)]),
             part([(" eine Aufführung", 120, 130), (" war dort.", 170, 179)])]
    retained, sample, _ = commit_prefix(parts, 0, 180 * RATE, False, False, "de")
    assert "".join(p["text"] for p in retained) == "Ein Satz."
    assert sample == 21 * RATE


def test_extension_then_pause_fallback_preserves_words_and_repetitions():
    parts = [part([("ja", 0.1, 1), (" ja", 1.1, 2),
                   (" in Berlin,", 30, 35), (" eine Aufführung", 36, 40),
                   (" und", 40.1, 41)])]
    assert commit_prefix(parts, 0, 180 * RATE, False, False, "de")[1] is None
    retained, sample, reason = commit_prefix(parts, 0, 240 * RATE, False, True, "de")
    assert "".join(p["text"] for p in retained) == "ja ja in Berlin,"
    assert sample == 35 * RATE
    assert "pause" in reason
    assert "".join(w["word"] for p in retained for w in p["words"]) == "ja ja in Berlin,"


def test_final_window_keeps_unfinished_sentence_and_silence_advances():
    parts = [part([("Ähm", 175, 176), (" ja", 176, 177)])]
    assert commit_prefix(parts, 174 * RATE, 180 * RATE, True, False, "de") == (
        parts, 180 * RATE, None)
    assert commit_prefix([], 0, 180 * RATE, False, False, "de") == ([], 180 * RATE, None)


def test_resume_uses_absolute_times():
    parts = [part([("Ja.", 200.1, 201), (" Weiter.", 360, 370)])]
    retained, sample, _ = commit_prefix(parts, 195 * RATE, 375 * RATE, False, False, "de")
    assert sample == 201 * RATE
    assert retained[0]["start"] == 200.1
    assert retained[0]["words"][0]["end"] == 201


def test_isolated_word_requests_context_then_advances():
    parts = [part([("Ja.", 10, 11)])]
    assert commit_prefix(parts, 0, 180 * RATE, False, False, "de")[1] is None
    retained, sample, reason = commit_prefix(parts, 0, 240 * RATE, False, True, "de")
    assert retained == parts
    assert sample == 11 * RATE
    assert reason
