"""transcribe() end to end with the model and the aligners stubbed out.

What these guard is plumbing between the pieces rather than any one of them:
what reaches the model as its language, which aligner survives an eviction,
what an empty file or a missing download turns into. Each failed without an
error of its own -- a wrong prompt, memory not coming back, or a message
naming an environment variable instead of the problem.
"""
import gc
import sys
import weakref

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")

from noScribe import voxtral_engine as v  # noqa: E402
from noScribe.voxtral_engine import SAMPLE_RATE  # noqa: E402
from test_loop_breaker import ENGLISH, GERMAN  # noqa: E402


def _wav(tmp_path, seconds, audio=None):
    """`seconds` of digital silence, or `audio` when given, as a WAV file."""
    p = tmp_path / "t.wav"
    if audio is None:
        audio = np.zeros(int(seconds * SAMPLE_RATE), dtype="float32")
    sf.write(p, audio, SAMPLE_RATE)
    return str(p)


class _Vox:
    """The model: canned texts in call order; records the language asked for."""

    def __init__(self, *texts):
        self.texts = list(texts)
        self.languages = []

    def transcribe_array(self, audio, language, max_new_tokens=4096, **kw):
        self.languages.append(language)
        return self.texts[min(len(self.languages) - 1, len(self.texts) - 1)]


class _FakeAligner:
    """An aligner that sits on the GPU, so evicting it asks for the memory back."""
    device = "mps"
    loaded = []

    def __init__(self, model):
        self.model = model
        _FakeAligner.loaded.append(weakref.ref(self))

    def align_words(self, words, audio, t_offset=0.0, depth=0):
        return [{"word": w, "start": t_offset + i * 0.5,
                 "end": t_offset + i * 0.5 + 0.4, "prob": 0.9}
                for i, w in enumerate(words)]


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
    """transcribe() with a fake model, fake aligners and plenty of RAM; the
    repo is a local directory so nothing is looked up on the hub."""
    _FakeAligner.loaded = []
    monkeypatch.setattr(v, "_total_ram_gb", lambda: 64.0)
    monkeypatch.setattr(v, "_Aligner", _FakeAligner)
    monkeypatch.setattr(v, "_unfetchable", lambda model: False)  # no network in tests
    repo = tmp_path / "voxtral-mini-8bit"
    repo.mkdir()

    def run(vox, seconds, audio=None, **kw):
        monkeypatch.setattr(v, "_Voxtral", lambda r: vox)
        return v.transcribe(_wav(tmp_path, seconds, audio), voxtral_repo=str(repo),
                            chunk_sec=v.HARD_MIN_CHUNK_SEC, **kw)
    return run


# --------------------------------------------------------------------------- #
# The language the caller asked for
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("spelled", ["auto", "Multilingual", ""])
def test_auto_reaches_the_model_as_no_language(stubbed, spelled):
    """"auto" was cut to its first two letters like any code and became the
    pinned language "au": written into the prompt as lang:au, used as the
    target of the translated-pass guard, and it froze the aligner on the
    multilingual model instead of following the text."""
    loaded = []
    orig = v._AlignerPool._load

    def spy(self, model, remember=True):
        loaded.append(model)
        return orig(self, model, remember)

    vox = _Vox(GERMAN, ENGLISH, GERMAN)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(v._AlignerPool, "_load", spy)
        stubbed(vox, 130, language=spelled)
    assert vox.languages and set(vox.languages) == {None}, vox.languages
    assert v.ALIGN_MODELS["de"] in loaded and v.ALIGN_MODELS["en"] in loaded, loaded


# --------------------------------------------------------------------------- #
# An evicted aligner really goes
# --------------------------------------------------------------------------- #
def test_an_evicted_aligner_is_not_held_by_the_chunk_loop(stubbed, monkeypatch):
    """transcribe() kept the previous chunk's aligner in a local until the next
    one replaced it -- and the pool evicts before it loads, so at the moment
    of eviction that local was still the last reference. _release_gpu_memory
    then freed nothing (its docstring has the measurement: 2.04 GB stayed
    resident while a local held the model)."""
    alive_at_release = []

    def release():
        gc.collect()
        alive_at_release.append(
            sum(1 for r in _FakeAligner.loaded if r() is not None))

    monkeypatch.setattr(v._AlignerPool, "MAX_CACHED", 1)
    monkeypatch.setattr(v._AlignerPool, "_release_gpu_memory", staticmethod(release))
    stubbed(_Vox(GERMAN, ENGLISH, GERMAN), 130, language=None)
    assert alive_at_release, "no aligner was ever evicted"
    assert alive_at_release == [0] * len(alive_at_release), alive_at_release


# --------------------------------------------------------------------------- #
# An empty file
# --------------------------------------------------------------------------- #
def test_an_empty_file_is_an_empty_transcript(monkeypatch, tmp_path):
    """Zero samples got as far as the log-Mel features, after the model load,
    and died there with "[as_strided] Negative dimensions not allowed".
    Whisper returns no segments for such a file; so does this, without loading
    anything."""
    def no_load(repo):
        raise AssertionError("the model was loaded for an empty file")

    monkeypatch.setattr(v, "_Voxtral", no_load)
    segments, info = v.transcribe(_wav(tmp_path, 0), voxtral_repo="voxtral-mini-8bit")
    assert segments == []
    assert info["duration"] == 0.0


def test_a_pass_without_text_still_moves_the_bar(stubbed):
    """A pass the model returned nothing for left the loop before its progress
    was reported, so when the last passes of a file were silent the bar stopped
    at the last one that had text -- here at a third of the file."""
    seen = []
    stubbed(_Vox(GERMAN, ""), 180, progress_cb=seen.append)
    assert seen[-1] == 100, seen


# --------------------------------------------------------------------------- #
# ram_reserve_gb=0
# --------------------------------------------------------------------------- #
def test_a_zero_ram_reserve_is_not_the_default(monkeypatch):
    """0 is falsy, so an explicit "hold nothing back" silently became the 7 GB
    default. The GUI maps its 0 to None before it gets here, so its default is
    unaffected; a direct caller asking for 0 gets 0."""
    monkeypatch.setattr(v, "_total_ram_gb", lambda: 24.0)
    repo = "voxtral-small-4bit"
    default = v._auto_chunk_sec(repo, None, None)
    none_held = v._auto_chunk_sec(repo, None, 0)
    assert none_held > default
    assert none_held == int(v.max_safe_chunk_sec(repo))


@pytest.mark.parametrize("ram, small", [(16.0, None), (24.0, 71), (32.0, 600)])
def test_pass_lengths_match_the_documented_table(monkeypatch, ram, small):
    """The pass lengths per RAM size that VOXTRAL.md's table, the small-4bit
    section of docs/voxtral-quantisation.md and docs/viterbi-numpy-brief.md
    print (mini8 10 min from 16 GB up; small refused, ~70 s, 10 min), and the
    ~12 GB mini8 needs: a refit of MEM_MODEL that moves them fails here
    instead of leaving the docs behind."""
    monkeypatch.setattr(v, "_total_ram_gb", lambda: ram)
    assert v._auto_chunk_sec("voxtral-mini-8bit") == 600
    assert round(v.min_ram_gb("voxtral-mini-8bit")) == 12
    if small is None:
        with pytest.raises(MemoryError):
            v._auto_chunk_sec("voxtral-small-4bit")
    else:
        assert v._auto_chunk_sec("voxtral-small-4bit") == small


# --------------------------------------------------------------------------- #
# A model that is not downloaded, with no internet
# --------------------------------------------------------------------------- #
@pytest.fixture
def hub(monkeypatch):
    """The state of the hub as _load_from_hub sees it: whether the model is in
    the cache, whether the hub answers, whether downloads are switched off."""
    def set_state(missing=True, reachable=False, offline=False):
        monkeypatch.setattr(v, "_needs_download", lambda repo: missing)
        monkeypatch.setattr(v, "_hub_reachable", lambda: reachable)
        monkeypatch.setattr(v, "_hub_offline", lambda: offline)
    return set_state


_OFFLINE = ("Cannot find an appropriate cached snapshot folder for the specified "
            "revision on the local disk and outgoing traffic has been disabled. To "
            "enable repo look-ups and downloads online, set 'HF_HUB_OFFLINE=0' as "
            "environment variable.")


def test_a_missing_voxtral_model_says_so_offline(monkeypatch, tmp_path, hub):
    """The job failed with huggingface_hub's own text, which tells the user to
    set an environment variable. What they need to know is that the model has
    not been downloaded and that it takes one online run."""
    hub_errors = pytest.importorskip("huggingface_hub.utils")

    def offline(repo):
        raise hub_errors.LocalEntryNotFoundError(_OFFLINE)

    hub(missing=True, reachable=False)
    monkeypatch.setattr(v, "_total_ram_gb", lambda: 64.0)
    monkeypatch.setattr(v, "_Voxtral", offline)
    repo = v.VOXTRAL_MODELS["voxtral-mini-8bit"]
    with pytest.raises(RuntimeError, match="not downloaded yet") as err:
        v.transcribe(_wav(tmp_path, 5), voxtral_repo=repo, need_timestamps=False)
    assert repo in str(err.value) and "5.6 GB" in str(err.value)
    assert isinstance(err.value.__cause__, hub_errors.LocalEntryNotFoundError)


@pytest.mark.parametrize("error", [
    OSError("Can't load feature extractor for 'x'. If you were trying to load it "
            "from 'https://huggingface.co/models', make sure you don't have a "
            "local directory with the same name."),   # transformers, offline
    TimeoutError("The read operation timed out"),    # a download that stalled
])
def test_a_missing_model_the_hub_cannot_deliver_says_so(monkeypatch, hub, error):
    """Offline, transformers raises a bare OSError for an aligner, with nothing
    chained that says why; a download that stalls ends in an error that is no
    OSError at all. Whether the model could be fetched is asked of the hub."""
    def failing(model):
        raise error

    hub(missing=True, reachable=False)
    monkeypatch.setattr(v, "_Aligner", failing)
    with pytest.raises(RuntimeError, match="alignment model .* not downloaded yet"):
        v._AlignerPool("de", None).aligner_for(GERMAN)


def test_a_load_that_fails_while_the_hub_answers_says_so_itself(monkeypatch, hub):
    """A stale token (401), an unwritable cache or a full disk: the hub is
    there, and "connect once" would be the wrong advice. transformers wraps
    the first two into a bare OSError, and hf_xet reports the last without an
    errno, so none of them can be told apart by the exception."""
    def failing(model):
        raise OSError("There was a specific connection error ... 401 Unauthorized")

    hub(missing=True, reachable=True)
    monkeypatch.setattr(v, "_Aligner", failing)
    with pytest.raises(OSError, match="401") as err:
        v._AlignerPool("de", None).aligner_for(GERMAN)
    assert not isinstance(err.value, RuntimeError)


def test_a_cached_model_that_fails_to_load_says_so_itself(monkeypatch, hub):
    def broken(model):
        raise OSError("corrupt weights")

    hub(missing=False, reachable=False)
    monkeypatch.setattr(v, "_Aligner", broken)
    with pytest.raises(OSError, match="corrupt weights"):
        v._AlignerPool("de", None).aligner_for(GERMAN)


def test_offline_by_setting_says_so(monkeypatch, hub):
    """With HF_HUB_OFFLINE set by the user, connecting would not help."""
    def offline(model):
        raise OSError("Can't load feature extractor")

    hub(missing=True, reachable=True, offline=True)
    monkeypatch.setattr(v, "_Aligner", offline)
    with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE"):
        v._AlignerPool("de", None).aligner_for(GERMAN)


def test_a_chunk_whose_aligner_cannot_be_fetched_uses_the_one_in_use(monkeypatch):
    """Offline on Auto, a chunk that reads as English while only the German
    aligner was ever downloaded ended the whole job after its pass had been
    decoded. The aligner already loaded aligns it instead, with a warning."""
    monkeypatch.setattr(v, "_Aligner", _FakeAligner)
    monkeypatch.setattr(v, "_unfetchable", lambda model: model == v.ALIGN_MODELS["en"])
    logs = []
    pool = v._AlignerPool(None, lambda level, msg: logs.append((level, msg)))
    assert pool.aligner_for(GERMAN).model == v.ALIGN_MODELS["de"]
    assert pool.aligner_for(ENGLISH).model == v.ALIGN_MODELS["de"]
    assert any(level == "warn" and v.ALIGN_MODELS["en"] in msg for level, msg in logs)


def test_a_set_language_whose_aligner_cannot_be_fetched_fails_before_decoding(
        stubbed, monkeypatch):
    """With the language set, its aligner is known before the first pass: the
    job used to decode a whole pass and only then fail on the aligner."""
    monkeypatch.setattr(v, "_unfetchable", lambda model: model == v.ALIGN_MODELS["de"])
    vox = _Vox(GERMAN)
    with pytest.raises(RuntimeError, match="alignment model .* not downloaded yet"):
        stubbed(vox, 70, language="de")
    assert vox.languages == []


def test_a_first_download_is_announced(monkeypatch, hub):
    """A 6 GB download with nothing in the log looks like a hang -- and one
    that cannot happen, offline, is not announced."""
    repo = v.VOXTRAL_MODELS["voxtral-mini-8bit"]
    logs = []

    def load(missing, offline):
        logs.clear()
        hub(missing=missing, reachable=True, offline=offline)
        v._load_from_hub(lambda: "model", "Voxtral model", repo, 5.6,
                         lambda lvl, msg: logs.append(msg))
        return logs

    assert any("Downloading" in m and "5.6 GB" in m for m in load(missing=True, offline=False))
    assert load(missing=False, offline=False) == []
    assert load(missing=True, offline=True) == []


def test_needs_download_asks_the_cache(monkeypatch, tmp_path):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda repo, filename: None)
    assert v._needs_download("some/repo")
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda repo, filename: "/cache/config.json")
    assert not v._needs_download("some/repo")
    assert not v._needs_download(str(tmp_path))       # a local directory


def test_a_download_that_stalls_says_so(monkeypatch, hub):
    """When the connection drops during the first download, huggingface_hub
    gives up with httpx's own error -- no OSError, so it slipped past the
    rewording and the user read "The read operation timed out". The error is
    the hub's own client's: httpx up to huggingface_hub 1.x, httpx2 from 2.0 on."""
    httpx = pytest.importorskip("huggingface_hub.utils").httpx

    def stalled(model):
        raise httpx.ReadTimeout("The read operation timed out")

    hub(missing=True, reachable=False)
    monkeypatch.setattr(v, "_Aligner", stalled)
    with pytest.raises(RuntimeError, match="not downloaded yet"):
        v._AlignerPool("de", None).aligner_for(GERMAN)


def test_the_hub_is_asked_without_httpx_installed(monkeypatch):
    """huggingface_hub 2.0 moved to httpx2, and a fresh install no longer brings
    httpx. Importing httpx directly then made every hub look unreachable, so a
    job whose aligner was not downloaded yet stopped with "no internet
    connection" while online."""
    utils = pytest.importorskip("huggingface_hub.utils")
    client = utils.httpx
    if client.__name__ != "httpx":                        # the hub's is httpx2
        monkeypatch.setitem(sys.modules, "httpx", None)  # httpx not installed
    monkeypatch.setattr(client, "head", lambda url, timeout: None)
    assert v._hub_reachable()


def test_a_refusal_names_what_the_model_really_needs(monkeypatch):
    """The refusal quoted the peak without the headroom it is checked with, so
    an 18 GB Mac read "needs about 17 GB ... does not fit in 18 GB"."""
    monkeypatch.setattr(v, "_total_ram_gb", lambda: 18.0)
    with pytest.raises(MemoryError) as err:
        v.max_safe_chunk_sec("voxtral-small-4bit")
    assert f"about {v.min_ram_gb('voxtral-small-4bit'):.0f} GB" in str(err.value)


# --------------------------------------------------------------------------- #
# Silence and noise: Voxtral invents, the diarization says nobody spoke
# --------------------------------------------------------------------------- #
def _sound(*parts):
    """Concatenated (seconds, dBFS) stretches of white noise; None is digital
    silence. -20 dBFS stands in for speech, -55 for a quiet room."""
    rng = np.random.default_rng(0)
    return np.concatenate([
        np.zeros(int(sec * SAMPLE_RATE), np.float32) if db is None else
        (rng.standard_normal(int(sec * SAMPLE_RATE)) * 10 ** (db / 20)).astype(np.float32)
        for sec, db in parts])


def _placing_aligner(at):
    """An aligner that puts word i at `at[i]` (seconds into the window, 0.3 s
    long); a time of None marks the word as spread (prob 0.0)."""
    class _Placing(_FakeAligner):
        def align_words(self, words, audio, t_offset=0.0, depth=0):
            out = []
            for w, t in zip(words, at):
                start = t_offset + (t or 0.0)
                out.append({"word": w, "start": start, "end": start + 0.3,
                            "prob": 0.0 if t is None else 0.9})
            return out
    return _Placing


TURN = [[0.0, 20.0, "S0"]]          # speech at -20 dBFS for 20 s, then the rest


def test_a_pass_nobody_speaks_in_is_not_decoded(stubbed):
    """A video call followed by 600 s of room noise ended, through the whole
    job, with a chatbot refusal spread over the noise-only last pass (see
    NO_SPEECH_PAD_SEC): a pass with no turn and no speech must not reach the
    model at all."""
    logs = []
    vox = _Vox("Das haben wir besprochen.")
    segs, _ = stubbed(vox, 0, audio=_sound((40, -20), (90, -55)), language="de",
                      speaker_turns=[[0.0, 40.0, "S0"]],
                      log_cb=lambda level, msg: logs.append(msg))
    # Three passes of ~43 s; the first holds the turn and is too short for a
    # head probe, so it is the only decode.
    assert len(vox.languages) == 1, f"{len(vox.languages)} decodes"
    assert sum("not transcribed" in m for m in logs) == 2, logs
    assert "".join(s["text"] for s in segs).strip() == "Das haben wir besprochen."


def test_a_quiet_pass_with_a_short_voice_in_it_is_decoded(stubbed):
    """The pass gate first averaged the energy over the whole pass, so half a
    second at speech level in 43 s of quiet -- a voice Nemotron gave no turn --
    came out 19 dB down and the pass was skipped unheard. Only a pass in which
    no frame reaches the gate is silence."""
    logs = []
    vox = _Vox("Das haben wir besprochen.")
    stubbed(vox, 0, audio=_sound((40, -20), (50, -55), (0.5, -20), (39.5, -55)),
            language="de", speaker_turns=[[0.0, 40.0, "S0"]],
            log_cb=lambda level, msg: logs.append(msg))
    assert len(vox.languages) == 2, f"{len(vox.languages)} decodes"
    assert sum("not transcribed" in m for m in logs) == 1, logs


def test_words_placed_in_silence_are_dropped(stubbed, monkeypatch):
    """A video call followed by 240 s of digital silence ended, through the
    whole job, with an invented "Vielen ... Dank." far past the last turn, and
    main.py wrote it under the last speaker (see NO_SPEECH_PAD_SEC). Words with
    no turn near them and quiet audio under them are not the recording's."""
    monkeypatch.setattr(v, "_Aligner", _placing_aligner([1.0, 2.0, 3.0, 35.0, 45.0]))
    logs = []
    segs, _ = stubbed(_Vox("Das ist gesagt. Vielen Dank."), 0,
                      audio=_sound((20, -20), (30, None)), language="de",
                      speaker_turns=TURN, log_cb=lambda level, msg: logs.append(msg))
    assert "".join(s["text"] for s in segs).strip() == "Das ist gesagt."
    assert any('dropped 2 word(s)' in m and '"Vielen Dank."' in m for m in logs), logs


@pytest.mark.parametrize("last_at, after_db, turns", [
    pytest.param(35.0, None, None, id="no diarization"),
    pytest.param(35.0, -20, TURN, id="loud"),
    pytest.param(None, None, TURN, id="spread"),
    pytest.param(20.0 + v.NO_SPEECH_PAD_SEC - 0.4, None, TURN, id="near a turn"),
])
def test_words_the_guard_cannot_judge_are_kept(stubbed, monkeypatch, last_at, after_db, turns):
    """Only what the level and the diarization both call silence is dropped.
    Without a diarization there is no turn to go by; audio at speech level is a
    voice Nemotron missed; a spread word has no real time; a word within
    NO_SPEECH_PAD_SEC of a turn is speech its edge cut short. Dropping any of
    them would take real words out of a transcript."""
    monkeypatch.setattr(v, "_Aligner", _placing_aligner([1.0, 2.0, 3.0, last_at]))
    segs, _ = stubbed(_Vox("Das ist gesagt. Danke."), 0,
                      audio=_sound((20, -20), (30, after_db)), language="de",
                      speaker_turns=turns)
    assert "".join(s["text"] for s in segs).strip() == "Das ist gesagt. Danke."
