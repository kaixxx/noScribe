"""Commit a stable prefix and retain audio context for the next ASR call."""

from .asr_runtime import RATE


def commit_prefix(parts, start_sample, end_sample, final, extended, language):
    """Return committed parts, next sample and an optional fallback explanation.

    None as next sample asks the caller to retry a longer window.
    """
    from .inference import TranscriptionSegment
    from .plugins.local_nemotron.segmentation import WordSpans, sentence_ends

    if final or not parts:
        return parts, end_sample, None
    words = [word for part in parts for word in part.get("words", [])]
    if not words:
        # Custom backends without word alignment keep their native segments.
        return parts, end_sample, None
    if len(words) == 1:
        if not extended:
            return [], None, None
        word_end = round(words[0]["end"] * RATE)
        if start_sample < word_end <= end_sample - 10 * RATE:
            return parts, word_end, "Only one word in the extended ASR window. Using its end as boundary."
        raise ValueError("No advancing word boundary within the extended ASR window")
    text = "".join(word["word"] for word in words)
    segment = TranscriptionSegment.from_mapping(dict(
        text=text, start=words[0]["start"], end=words[-1]["end"], words=words))
    spans = WordSpans.from_segment(segment)
    if spans is None:
        raise ValueError("Cannot choose an ASR boundary from inconsistent word timestamps")
    cutoff = end_sample / RATE - 10
    boundaries = sentence_ends(text, language)
    eligible = [
        i for i in range(1, len(words))
        if start_sample < round(words[i - 1]["end"] * RATE) < end_sample
        and words[i - 1]["end"] <= cutoff
        and words[i]["start"] >= words[i - 1]["end"]
    ]
    sentences = [i for i in eligible
                 if len(text[:spans.offsets[i]].rstrip()) in boundaries]
    reason = None
    if sentences:
        keep = sentences[-1]
    elif not extended:
        return [], None, None
    else:
        pauses = [i for i in eligible
                  if words[i]["start"] - words[i - 1]["end"] >= 0.3]
        if not eligible:
            raise ValueError("No advancing word boundary within the extended ASR window")
        keep = pauses[-1] if pauses else eligible[-1]
        reason = ("No safe sentence boundary in extended ASR window. "
                  "Using a word boundary" + (" at a speech pause." if pauses else "."))
    committed = spans.slice(0, keep)
    result = WordSpans.from_segment(committed)
    sentences = result.sentences(language) if result else [committed]
    retained = [
        dict(text=part.text, start=part.start, end=part.end,
             words=[dict(word=w.word, start=w.start, end=w.end, prob=w.probability)
                    for w in part.words])
        for part in sentences
    ]
    return retained, round(words[keep - 1]["end"] * RATE), reason
