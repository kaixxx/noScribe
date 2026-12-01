import contextlib
import os
import platform
import sys
from ...worker_errors import WorkerState
from ..diarization_audio import load_waveform, select_device

if sys.version_info >= (3, 12):
    import importlib.resources as impres
else:
    import importlib_resources as impres

@contextlib.contextmanager
def hide_speechbrain():
    """Keep SpeechBrain out of reach while the diarization pipeline is loaded.

    SpeechBrain is an optional pyannote embedding backend that noScribe's
    bundled pipeline does not use. Older source installations may still have an
    incompatible SpeechBrain version installed, and pyannote's optional import
    would then fail before our pipeline is loaded. Hiding it turns any failure
    into the ImportError pyannote expects, so it records the backend as
    unavailable.

    It has to cover ``Pipeline.from_pretrained``: importing ``Pipeline`` does not
    reach SpeechBrain, because pyannote's package init is lazy and the module
    with the optional import is only loaded when ``from_pretrained`` resolves
    the pipeline class named in config.yaml.
    """
    previous_speechbrain = sys.modules.get("speechbrain")
    sys.modules["speechbrain"] = None
    try:
        yield
    finally:
        if previous_speechbrain is None:
            sys.modules.pop("speechbrain", None)
        else:
            sys.modules["speechbrain"] = previous_speechbrain


def pyannote_proc_entrypoint(args: dict, q):
    """Runs diarization in a child process and streams progress/logs.
    Messages:
      {"type":"log","level":"info|warn|error|debug","msg":str}
      {"type":"progress","step":str,"pct":int}
      {"type":"result","ok":True,"segments":[{"start":ms,"end":ms,"label":str}]}
      {"type":"state","device":str|None,"stage":str}
      Failed results include the structured fields from worker_errors.error_result.
    """
    state = WorkerState(q, args.get('device'))
    try:
        state.update('imports')
        import torch
        if platform.system() == "Darwin" and platform.machine() == "x86_64":
           torch.set_num_threads(1)        
        # pyannote's stack (torchmetrics, pyannote's own plotting helpers)
        # imports matplotlib, and matplotlib builds its font cache on first
        # import by asking the OS for every installed font.  noScribe never
        # draws a plot, so the scan is pure cost: 28 s on a cold cache on an
        # M1 against 4 s without it, and on macOS it crashes with
        # KeyError: '_items' when `system_profiler SPFontsDataType` returns
        # an incomplete record (matplotlib#32328, fixed only from matplotlib
        # 3.12).  MPL_IGNORE_SYSTEM_FONTS (honoured from matplotlib 3.11)
        # limits the cache to matplotlib's bundled fonts.  That cache is keyed
        # by font-cache schema version rather than its contents, so it must not
        # land in the user-wide ~/.matplotlib, where another matplotlib process
        # could take the fonts-less list as authoritative; noScribe's own cache
        # directory keeps it private, and an inherited MPLCONFIGDIR is
        # overridden for the same reason.  The font setting uses setdefault so
        # a deliberate override is respected.
        import appdirs
        os.environ.setdefault("MPL_IGNORE_SYSTEM_FONTS", "1")
        os.environ["MPLCONFIGDIR"] = os.path.join(
            appdirs.user_cache_dir("noScribe"), "matplotlib")
        # pyannote enables usage telemetry by default, including recording
        # duration and speaker-count settings. Keep noScribe processing local,
        # even if the parent environment enables telemetry for other apps.
        os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
        from pyannote.audio import Pipeline

        def plog(level, msg):
            try:
                q.put({"type": "log", "level": level, "msg": str(msg)})
            except Exception:
                pass

        class SimpleProgressHook:
            def __init__(self):
                self.step_name = None

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def __call__(self, step_name, step_artifact, file=None, total=None, completed=None):
                if completed is None:
                    completed = total = 1
                pct = int(completed / total * 100) if total else 100
                if pct > 100:
                    pct = 100
                try:
                    q.put({"type": "progress", "step": str(step_name), "pct": pct})
                except Exception:
                    pass

        audio_file = args.get("audio_path")
        num_speakers = args.get("num_speakers")
        if not os.path.exists(audio_file):
            raise FileNotFoundError(audio_file)

        plog("debug", "Subprocess (diarize) started. Initializing PyAnnote pipeline...")
        
        state.update('device_selection')
        device = select_device(args.get('device'))

        state.update('model_loading', device=device)
        with impres.as_file((impres.files(__package__) / "model")) as mypath, hide_speechbrain():
            pipeline = Pipeline.from_pretrained(mypath)
        state.update('audio_loading')
        waveform, sample_rate = load_waveform(audio_file)
        state.update('device_transfer')
        pipeline.to(torch.device(device))
        plog("info", f"using {device}")

        seg_list = []
        state.update('diarization')
        with SimpleProgressHook() as hook:
            if num_speakers is not None:
                diarization = pipeline({"waveform": waveform, "sample_rate": sample_rate}, hook=hook, num_speakers=num_speakers)
            else:
                diarization = pipeline({"waveform": waveform, "sample_rate": sample_rate}, hook=hook)

        for turn, speaker in diarization.speaker_diarization:
            seg_list.append({
                'start': int(turn.start * 1000),
                'end': int(turn.end * 1000),
                'label': speaker,
            })

        try:
            q.put({"type": "result", "ok": True, "segments": seg_list})
        except Exception:
            pass

    except Exception as e:
        try:
            q.put(state.failure(e))
        except Exception:
            pass

