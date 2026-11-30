# noScribe - AI-powered Audio Transcription
# Copyright (C) 2025 Kai Dröge
# ported to MAC by Philipp Schneider (gernophil)

# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
# An additional CUDA permission for copyright interests controlled by Kai Dröge
# is set out in CUDA-EXCEPTION.txt.

import argparse
import datetime
import html
import json
import locale
import logging
import multiprocessing as mp
import os
import platform
import queue as pyqueue
import re
import sys
import time
import tkinter as tk
import traceback
import urllib
import urllib.parse
import webbrowser
from functools import partial
from pathlib import Path
from subprocess import Popen, run
from tempfile import TemporaryDirectory
from threading import Thread, get_ident

if sys.version_info >= (3, 12):
    import importlib.resources as impres
else:
    import importlib_resources as impres

import AdvancedHTMLParser
import appdirs
import customtkinter as ctk
import i18n
import yaml
from customtkinter.windows.widgets.scaling import CTkScalingBaseClass
from faster_whisper.audio import decode_audio
from faster_whisper.vad import VadOptions, get_speech_timestamps
from i18n import t
from PIL import Image

from . import audio, exception, transcription, utils, voice_check
from .config import load_config
from .CTkToolTips import CTkToolTip
from .inference import (
    DiarizationRequest,
    DiarizationSegment,
    InferenceWorkflowRequest,
    InferenceWorkerError,
    LOCAL_DIARIZATION_BACKEND,
    LOCAL_NEMOTRON_BACKEND,
    LOCAL_WHISPER_BACKEND,
    LocalWorkerSettings,
    TranscriptionRequest,
    TranscriptionSegment,
)
from .jobs import JobStatus, TranscriptionJob, TranscriptionQueue
from .models import ModelRef
from .plugins.factory import (
    create_builtin_registry,
    register_remote_profiles,
    sync_remote_profiles,
)
from .plugins.local_nemotron.settings import NemotronWorkerSettings
from .plugins.manifest import ExecutionType
from .plugins.remote_http import NOSCRIBE_HTTP_DRIVER, RemoteHttpPlugin
from .plugins.remote_profiles import (
    REMOTE_PROFILE_SCHEMA_VERSION,
    RemoteBackendProfile,
    delete_remote_profile,
    load_remote_profiles,
    new_remote_profile_id,
    save_remote_profile,
)
from .tkHyperlinkManager import HyperlinkManager
from .worker_errors import WorkerError, WorkerRetryError

if platform.system() == "Darwin": # = MAC
    from subprocess import check_output
    if platform.machine() == "x86_64":
        # prevent OMP: Error #15: Initializing libomp.dylib, but found
        # libiomp5.dylib already initialized.
        os.environ['KMP_DUPLICATE_LIB_OK']='True'

if platform.system() == 'Windows':
    import cpufeature

# In the compiled version (no command line), stdout is None which might lead to errors
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w")

 # Pyinstaller fix, used to open multiple instances on Mac
mp.freeze_support()


# Initialize logging facility
logging.basicConfig()
logging.getLogger("faster_whisper").setLevel(logging.DEBUG)
logger = logging.getLogger()

app_version = '0.8'
app_year = '2026'
REMOTE_MODEL_REFRESH_SECONDS = 15.0

ctk.set_appearance_mode('dark')
ctk.set_default_color_theme('blue')

default_html = """
<!DOCTYPE HTML PUBLIC "-//W3C//DTD HTML 4.0//EN" "http://www.w3.org/TR/REC-html40/strict.dtd">
<html >
<head >
<meta charset="UTF-8" />
<meta name="qrichtext" content="1" />
<style type="text/css" >
p, li { white-space: pre-wrap; }
</style>
<style type="text/css" > 
 p { font-size: 0.9em; } 
 .MsoNormal { font-family: "Arial"; font-weight: 400; font-style: normal; font-size: 0.9em; }
 @page WordSection1 {mso-line-numbers-restart: continuous; mso-line-numbers-count-by: 1; mso-line-numbers-start: 1; }
 div.WordSection1 {page:WordSection1;} 
</style>
</head>
<body style="font-family: 'Arial'; font-weight: 400; font-style: normal" >
</body>
</html>"""

languages = {
    "Auto": "auto",
    "Multilingual": "multilingual",
    "Afrikaans": "af",
    "Arabic": "ar",
    "Armenian": "hy",
    "Azerbaijani": "az",
    "Belarusian": "be",
    "Bosnian": "bs",
    "Bulgarian": "bg",
    "Catalan": "ca",
    "Chinese": "zh",
    "Croatian": "hr",
    "Czech": "cs",
    "Danish": "da",
    "Dutch": "nl",
    "English": "en",
    "Estonian": "et",
    "Finnish": "fi",
    "French": "fr",
    "Galician": "gl",
    "German": "de",
    "Greek": "el",
    "Hebrew": "he",
    "Hindi": "hi",
    "Hungarian": "hu",
    "Icelandic": "is",
    "Indonesian": "id",
    "Italian": "it",
    "Japanese": "ja",
    "Kannada": "kn",
    "Kazakh": "kk",
    "Korean": "ko",
    "Latvian": "lv",
    "Lithuanian": "lt",
    "Macedonian": "mk",
    "Malay": "ms",
    "Marathi": "mr",
    "Maori": "mi",
    "Nepali": "ne",
    "Norwegian": "no",
    "Persian": "fa",
    "Polish": "pl",
    "Portuguese": "pt",
    "Romanian": "ro",
    "Russian": "ru",
    "Serbian": "sr",
    "Slovak": "sk",
    "Slovenian": "sl",
    "Spanish": "es",
    "Swahili": "sw",
    "Swedish": "sv",
    "Tagalog": "tl",
    "Tamil": "ta",
    "Thai": "th",
    "Turkish": "tr",
    "Ukrainian": "uk",
    "Urdu": "ur",
    "Vietnamese": "vi",
    "Welsh": "cy",
}

suppported_locales = ["de", "en", "es", "fr", "it", "ja", "pt", "ru", "zh"]

# config
config_dir = appdirs.user_config_dir('noScribe')
if not os.path.exists(config_dir):
    os.makedirs(config_dir)

config_file = os.path.join(config_dir, 'config.yml')

config_result = load_config(config_file)
config = config_result.config
config_error = config_result.error
_config_can_save = not (config_error is not None and config_result.backup_path is None)
if config_error:
    logger.warning(config_error)
    
def get_config(key: str, default) -> str:
    """ Get a config value, set it if it doesn't exist """
    if key not in config:
        config[key] = default
    return config[key]

def get_config_flag(key: str, default: bool) -> bool:
    """ Get an on/off config value. noScribe writes the strings 'True' and 'False',
    but a hand-edited config.yml may hold a YAML boolean (true, False, yes, off)
    or 1 and 0. Anything else keeps the default. """
    value = str(get_config(key, str(default))).strip().lower()
    if value in ('true', 'yes', 'on', '1'):
        return True
    if value in ('false', 'no', 'off', '0'):
        return False
    return default

# Runtime CPU fallback must not overwrite these saved preferences.
force_pyannote_cpu = get_config_flag('force_pyannote_cpu', False)
force_nemotron_cpu = get_config_flag('force_nemotron_cpu', False)
force_whisper_cpu = get_config_flag('force_whisper_cpu', False)

PAUSE_OPTIONS = ['none', '1sec+', '2sec+', '3sec+']

# Diarization plugins that run on this machine and may retry on its CPU.
LOCAL_DIARIZATION_BACKENDS = {LOCAL_DIARIZATION_BACKEND: 'pyannote', LOCAL_NEMOTRON_BACKEND: 'nemotron'}


def pause_label(pause) -> str:
    """Map the pause-threshold option index back to its display label.

    Deliberately not translated. These are the identifiers the user picks in
    the dropdown and passes to --pause, and they are what gets stored in the
    config; a transcript naming the setting something the app never showed
    would be worse than an English word in a German header. The yes/no values
    next to it are translated because they render a boolean, which has no
    user-facing token at all.
    """
    # bool is a subclass of int, so it would index the list instead of taking
    # the fallback below.
    if isinstance(pause, int) and not isinstance(pause, bool) \
            and 0 <= pause < len(PAUSE_OPTIONS):
        return PAUSE_OPTIONS[pause]
    return str(pause)

def version_higher(version1, version2, subversion_level=99) -> int:
    """Will return 
    1 if version1 is higher
    2 if version2 is higher
    0  if both are equal 
    
    subversion_level: Adjusts how deep suversions are compared. 
                      If subversion_level = 1, "0.7.3" and "0.7.4" will be equal, because the comparison
                      stops after the first level of subversions ("0.7").  
                      Default: 99
    """
    version1_elems = version1.split('.')
    version2_elems = version2.split('.')
    # make both versions the same length
    elem_num = max(len(version1_elems), len(version2_elems))
    while len(version1_elems) < elem_num:
        version1_elems.append('0')
    while len(version1_elems) < elem_num:
        version1_elems.append('0')
    for i in range(elem_num):
        if int(version1_elems[i]) > int(version2_elems[i]):
            return 1
        elif int(version2_elems[i]) > int(version1_elems[i]):
            return 2
        if i >= subversion_level:
            break
    # must be completely equal
    return 0
    
config['app_version'] = app_version

# Transcript formats noScribe can write: extension -> description. Used both for
# the file type list of the save dialog and for the format dialog of a batch, so
# the user sees the same names everywhere.
OUTPUT_FILETYPES = {
    'html': 'noScribe Transcript',
    'txt': 'Text only',
    'vtt': 'WebVTT Subtitles (also for EXMARaLDA)',
}

def save_config():
    if not _config_can_save:
        return
    with open(config_file, 'w', encoding='utf-8') as file:
        yaml.safe_dump(config, file, allow_unicode=True)

save_config()

def _show_startup_error(message: str) -> None:
    """Show a message box during startup failures if possible."""
    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        tk.messagebox.showerror(title='noScribe', message=message)
    except Exception as tk_error:
        print(f"ERROR: {message}", file=sys.stderr)
    finally:
        if root is not None:
            root.destroy()

# determine optimal number of threads for faster-whisper (depending on cpu cores)
if platform.system() == 'Windows':
    number_threads = get_config('threads', cpufeature.CPUFeature["num_physical_cores"])
elif platform.system() == "Linux":
    number_threads = get_config('threads', os.cpu_count() if os.cpu_count() is not None else 4)
elif platform.system() == "Darwin": # = MAC
    if platform.machine() == "arm64":
        cpu_count = int(check_output(["sysctl", "-n", "hw.perflevel0.logicalcpu_max"]))
    elif platform.machine() == "x86_64":
        cpu_count = int(check_output(["sysctl", "-n", "hw.logicalcpu_max"]))
    else:
        raise Exception("Unsupported mac")
    number_threads = get_config('threads', int(cpu_count * 0.75))
else:
    raise Exception('Platform not supported yet.')

# timestamp regex
timestamp_re = re.compile(r'\[\d\d:\d\d:\d\d.\d\d\d --> \d\d:\d\d:\d\d.\d\d\d\]')


# GUI presentation for the UI-independent job model.
def format_job_summary(
    job: TranscriptionJob, transcription_model_name: str | None = None
) -> str:
    """Build a localized, multi-line summary for GUI tooltips."""
    lines = []

    def yn(value: bool) -> str:
        return '✓' if bool(value) else '✗'

    out_name = os.path.basename(job.transcript_file) if job.transcript_file else ''
    lines.append(f"{t('job_tt_transcript_file')} {out_name}")

    start_txt = utils.ms_to_str(job.start) if job.start > 0 else '00:00:00'
    stop_txt = utils.ms_to_str(job.stop) if job.stop > 0 else 'end'
    lines.append(f"{t('label_start')} {start_txt}")
    lines.append(f"{t('label_stop')} {stop_txt}")
    lines.append(f"{t('label_language')} {_job_language_name(job)}")

    model_name = transcription_model_name or job.transcription_model.model_id
    lines.append(f"{t('label_whisper_model')} {model_name}")
    lines.append(f"{t('label_pause')} {pause_label(job.pause)}")
    lines.append(f"{t('label_speaker')} {_job_speaker_setting(job)}")
    if job.speaker_names:
        lines.append(f"{t('label_speaker_names')} {', '.join(job.speaker_names)}")
    lines.append(f"{t('label_overlapping')} {yn(job.overlapping)}")
    lines.append(f"{t('label_disfluencies')} {yn(job.disfluencies)}")
    lines.append(f"{t('label_timestamps')} {yn(job.timestamps)}")
    return "\n".join(line for line in lines if line)


def transcription_model_name(model_labels: dict[str, str], model: ModelRef) -> str:
    """Return the same model label that the model selector shows."""
    return model_labels.get(str(model), model.model_id)


def format_transcript_options(
    job: TranscriptionJob, model_name: str, diarization_name: str | None = None
) -> str:
    """Build the localized options line stored in the transcript header.

    diarization_name names the engine behind the speakers, as in "auto (Nemotron)"."""
    options = []
    # Use a non-ASCII colon in times so MAXQDA does not interpret these
    # header values as transcript time markers.
    if job.start > 0:
        options.append(
            f'{t("label_start")} {utils.ms_to_str(job.start)}'.replace(':', '꞉')
        )
    if job.stop > 0:
        options.append(
            f'{t("label_stop")} {utils.ms_to_str(job.stop)}'.replace(':', '꞉')
        )
    language_name = _job_language_name(job)
    language_code = job.language or ('multilingual' if job.multilingual else 'auto')
    options.append(f'{t("label_language")} {language_name} ({language_code})')
    options.append(f'{t("label_whisper_model")} {model_name}')
    engine = f' ({diarization_name})' if diarization_name and job.diarization_enabled else ''
    options.append(f'{t("label_speaker")} {_job_speaker_setting(job)}{engine}')
    if job.speaker_names:
        options.append(f'{t("label_speaker_names")} {", ".join(job.speaker_names)}')
    # Store localized yes/no values instead of Python's True/False literals.
    yes, no = t('opt_yes'), t('opt_no')
    options.append(f'{t("label_overlapping")} {yes if job.overlapping else no}')
    options.append(f'{t("label_timestamps")} {yes if job.timestamps else no}')
    options.append(f'{t("label_disfluencies")} {yes if job.disfluencies else no}')
    options.append(f'{t("label_pause")} {pause_label(job.pause)}')
    return ' | '.join(options)


def _job_language_name(job: TranscriptionJob) -> str:
    if job.multilingual:
        return 'Multilingual'
    if job.language is None:
        return 'Auto'
    return next(
        (name for name, code in languages.items() if code == job.language),
        job.language,
    )


def _num_speakers(speaker_setting) -> int | None:
    """The fixed number of speakers a speaker setting asks for, or None."""
    return int(speaker_setting) if str(speaker_setting).isdigit() else None


def _segment_dict(segment: TranscriptionSegment) -> dict:
    """A segment as the worker sent it, the form noScribe.voice_check reads;
    TranscriptionSegment.from_mapping() turns it back."""
    return {
        'start': segment.start, 'end': segment.end, 'text': segment.text,
        'words': [{'word': w.word, 'start': w.start, 'end': w.end, 'prob': w.probability}
                  for w in segment.words],
    }


def _job_speaker_setting(job: TranscriptionJob) -> str:
    if not job.diarization_enabled:
        return 'none'
    return str(job.num_speakers) if job.num_speakers is not None else 'auto'


def _model_ref(value: str) -> ModelRef:
    """Accept a qualified ref or migrate a legacy bare local model ID."""
    return (
        ModelRef.parse(value)
        if ':' in value
        else ModelRef(LOCAL_WHISPER_BACKEND, value)
    )


def confirm_output_override(
        queue: TranscriptionQueue,
        transcript_file: str,
        ignore_job: TranscriptionJob | None = None) -> bool:
    """Ask before reusing an output path already present in the queue."""
    if queue.has_output_conflict(transcript_file, ignore_job=ignore_job):
        return tk.messagebox.askyesno(title='noScribe', message=t('output_override'))
    return True


# Command Line Interface

def parse_speaker_names(speaker_names):
    """Turn a "Mona, Lena" string (or a list) into a clean list of names.

    The names are later mapped to the diarization speakers in order of their
    first appearance in the audio, and end up verbatim in the
    `ts_{start}_{end}_{speaker}` audio-sync anchors. Sanitizing them here is
    the only defense those anchors get, because their readers parse them
    differently: an underscore is the anchor's field separator (and
    noScribeEdit splits on it without a limit, so it would truncate the name),
    `<`, `>`, `"` and `&` would break the surrounding HTML attribute, and a
    colon is the "Name: text" label separator that utils.html_to_webvtt strips
    speaker lines by.
    """
    if not speaker_names:
        return []
    if isinstance(speaker_names, str):
        speaker_names = re.split(r'[,;]', speaker_names)
    names = []
    for n in speaker_names:
        n = (n or '').replace('_', ' ')
        n = re.sub(r'[<>"&:]', '', n)
        n = re.sub(r'\s+', ' ', n).strip()
        if n:
            names.append(n)
    return names


def create_transcription_job(audio_file=None, transcript_file=None, start_time=None, stop_time=None,
                           language_name=None, transcription_model=None, diarization_model=None,
                           speaker_detection=None,
                           speaker_names=None,
                           overlapping=None, timestamps=None, disfluencies=None, pause=None,
                           cli_mode=False) -> TranscriptionJob:
    """Create a TranscriptionJob with all default values
    
    This function handles both CLI and GUI job creation, ensuring all defaults
    are consistent between both modes.
    """
    job = TranscriptionJob()
    
    # File paths
    job.audio_file = audio_file or ''
    job.transcript_file = transcript_file or ''
    if job.transcript_file:
        if job.output_format not in ['html', 'txt', 'vtt']:
            raise Exception(t('err_unsupported_output_format', file_type=job.output_format))
    
    # Time range
    job.start = start_time if start_time is not None else 0
    job.stop = stop_time if stop_time is not None else 0
    
    # Language - handle both language names and codes
    if language_name:
        if language_name in languages.values():
            job.multilingual = language_name == 'multilingual'
            job.language = None if language_name in ('auto', 'multilingual') else language_name
        elif language_name in languages.keys():
            job.multilingual = language_name == 'Multilingual'
            job.language = None if language_name in ('Auto', 'Multilingual') else languages[language_name]
        else:
            raise ValueError(f"Unknown language: {language_name}")

    if isinstance(transcription_model, ModelRef):
        job.transcription_model = transcription_model
    elif transcription_model:
        model_value = str(transcription_model)
        job.transcription_model = (
            ModelRef.parse(model_value)
            if ':' in model_value
            else ModelRef(LOCAL_WHISPER_BACKEND, model_value)
        )
    if isinstance(diarization_model, ModelRef):
        job.diarization_model = diarization_model
    elif diarization_model:
        job.diarization_model = ModelRef.parse(str(diarization_model))
    
    # Processing options with defaults
    speaker_setting = speaker_detection if speaker_detection is not None else 'auto'
    job.diarization_enabled = speaker_setting != 'none'
    job.num_speakers = _num_speakers(speaker_setting)
    # Hidden GUI names must not appear in job metadata when detection is off.
    job.speaker_names = parse_speaker_names(speaker_names) if job.diarization_enabled else []
    job.overlapping = bool(overlapping) if overlapping is not None else True
    job.timestamps = bool(timestamps) if timestamps is not None else False
    job.disfluencies = bool(disfluencies) if disfluencies is not None else True
    
    # Pause setting
    if pause is not None:
        if isinstance(pause, str):
            if pause in PAUSE_OPTIONS:
                job.pause = PAUSE_OPTIONS.index(pause)
            else:
                job.pause = 1  # default to '1sec+'
        else:
            job.pause = pause
    else:
        job.pause = 1  # default to '1sec+'
    
    job.auto_save = get_config_flag('auto_save', True)

    # Check for invalid VTT options
    if job.output_format == 'vtt' and (job.pause > 0 or job.overlapping or job.timestamps):
        if cli_mode:
            print("Warning: VTT format doesn't support pause markers, overlapping speech, or timestamps. These options will be disabled.")
        job.pause = 0
        job.overlapping = False
        job.timestamps = False
    
    return job


def select_diarization_model(inference_backend, transcription_model: ModelRef,
                             num_speakers: int | None = None) -> ModelRef:
    """Prefer diarization on the selected remote profile, then the local engine
    that `diarization_engine` in config.yml names, then local Pyannote.

    `auto` (the default) takes Nemotron when its weights are on disk, shipped in
    models/ or in the Hugging Face cache, so it never starts a download;
    `nemotron` downloads them on first use, `pyannote` keeps the old engine.
    On a server the setting chooses among the engines it offers, and `auto` takes
    its Nemotron wherever it has one: what a server offers, its operator installed.
    Nemotron finds the number of speakers itself and cannot be held to one, so a
    job with a fixed number stays with Pyannote, here or on the server."""
    models = inference_backend.list_models("diarization")
    engine = str(get_config('diarization_engine', 'auto')).lower()
    on_server = [model for model in models
                 if model.ref.backend_id == transcription_model.backend_id]
    if num_speakers is not None:
        on_server = [model for model in on_server if model.engine != 'nemotron']
    if on_server:
        wanted = 'pyannote' if engine == 'pyannote' else 'nemotron'
        chosen = next((model for model in on_server if model.engine == wanted), on_server[0])
        return chosen.ref
    nemotron = ModelRef(LOCAL_NEMOTRON_BACKEND, "default")
    if num_speakers is None and any(model.ref == nemotron for model in models):
        if engine == 'nemotron' or (
                engine == 'auto' and inference_backend.get(LOCAL_NEMOTRON_BACKEND).ready()):
            return nemotron
    local_default = ModelRef(LOCAL_DIARIZATION_BACKEND, "default")
    if any(model.ref == local_default for model in models):
        return local_default
    if models:
        return models[0].ref
    return local_default


def model_uses_remote_backend(inference_backend, model: ModelRef) -> bool:
    return (
        inference_backend.get(model.backend_id).manifest.execution.type
        is ExecutionType.REMOTE
    )


def _backend_configuration_busy(app) -> bool:
    if app.inference_backend.busy:
        return True
    active_states = {
        JobStatus.AUDIO_CONVERSION,
        JobStatus.WAITING_FOR_SERVER,
        JobStatus.SPEAKER_IDENTIFICATION,
        JobStatus.TRANSCRIPTION,
        JobStatus.CANCELING,
    }
    return any(job.status in active_states for job in app.queue.jobs)


def create_job_from_cli_args(args) -> TranscriptionJob:
    """Create a TranscriptionJob from command line arguments"""
    # Parse time arguments
    start_time = utils.str_to_ms(args.start) if args.start else None
    stop_time = utils.str_to_ms(args.stop) if args.stop else None

    return create_transcription_job(
        audio_file=args.audio_file,
        transcript_file=args.output_file,
        start_time=start_time,
        stop_time=stop_time,
        language_name=args.language,
        transcription_model=args.model,
        speaker_detection=args.speaker_detection,
        speaker_names=args.speaker_names,
        overlapping=args.overlapping,
        timestamps=args.timestamps,
        disfluencies=args.disfluencies,
        pause=args.pause,
        cli_mode=True
    )

def parse_cli_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='noScribe - AI-powered Audio Transcription',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m noScribe audio.wav transcript.html
  python -m noScribe audio.mp3 transcript.txt --language en --speaker-detection 2
  python -m noScribe audio.wav transcript.vtt --start 00:01:30 --stop 00:05:00
  python -m noScribe --help-models  # Show available models
        """
    )
    
    # Special argument to show available models
    parser.add_argument('--help-models', action='store_true',
                       help='Show available Whisper models and exit')
    
    # Required arguments (when not using --help-models)
    parser.add_argument('audio_file', nargs='?',
                       help='Input audio file path')
    parser.add_argument('output_file', nargs='?', 
                       help='Output transcript file path (.html, .txt, or .vtt)')
    
    # Optional arguments
    parser.add_argument('--no-gui', action='store_true', default=False,
                       help='Run without showing the GUI (headless mode)')
    parser.add_argument('--start', default=None,
                       help='Start time (format: HH:MM:SS)')
    parser.add_argument('--stop', default=None,
                       help='Stop time (format: HH:MM:SS)')
    parser.add_argument('--language', default=None,
                       help='Language code (e.g., en, de, fr) or "auto" for auto-detection')
    parser.add_argument('--model', default=None,
                       help='Qualified model reference (for example local-whisper:precise); legacy bare local model IDs are also accepted')
    parser.add_argument('--speaker-detection', choices=['none', 'auto', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10'], default=None,
                       help='Speaker detection/diarization setting')
    parser.add_argument('--speaker-names', default=None,
                       help='Comma-separated names mapped to speakers in order of first appearance, e.g. "Mona, Lena"')
    parser.add_argument('--overlapping', action='store_true', default=None, 
                       help='Enable overlapping speech detection')
    parser.add_argument('--no-overlapping', action='store_false', dest='overlapping', default=None,
                       help='Disable overlapping speech detection')
    parser.add_argument('--timestamps', action='store_true', default=None,
                       help='Include visible timestamps in the transcript')
    parser.add_argument('--no-timestamps', action='store_false', dest='timestamps', default=None,
                       help='Exclude visible timestamps from the transcript')
    parser.add_argument('--disfluencies', action='store_true', default=None,
                       help='Include disfluencies (uh, um, etc.) in transcript')
    parser.add_argument('--no-disfluencies', action='store_false', dest='disfluencies', default=None,
                       help='Exclude disfluencies from transcript')
    parser.add_argument('--pause', choices=PAUSE_OPTIONS, default=None,
                       help='Mark pauses in transcript')
    
    return parser.parse_args()


class TimeEntry(ctk.CTkEntry): # special Entry box to enter time in the format hh:mm:ss
                               # based on https://stackoverflow.com/questions/63622880/how-to-make-python-automatically-put-colon-in-the-format-of-time-hhmmss
    def __init__(self, master, **kwargs):
        ctk.CTkEntry.__init__(self, master, **kwargs)
        vcmd = self.register(self.validate)

        self.bind('<Key>', self.format)
        self.configure(validate="all", validatecommand=(vcmd, '%P'))

        self.valid = re.compile(r'^\d{0,2}(:\d{0,2}(:\d{0,2})?)?$', re.I)

    def validate(self, text):
        if text == '':
            return True
        elif ''.join(text.split(':')).isnumeric():
            return not self.valid.match(text) is None
        else:
            return False

    def format(self, event):
        if event.keysym not in ['BackSpace', 'Shift_L', 'Shift_R', 'Control_L', 'Control_R']:
            i = self.index('insert')
            if i in [2, 5]:
                if event.char != ':':
                    if self.get()[i:i+1] != ':':
                        self.insert(i, ':')

class JobEntryFrame(ctk.CTkFrame, CTkScalingBaseClass):
    """A custom frame that can display a progress bar as its background with text overlays"""
    
    def __init__(self, master, progress=0.0, progress_color=None, **kwargs):
        ctk.CTkFrame.__init__(self, master, **kwargs)
        CTkScalingBaseClass.__init__(self, scaling_type="widget")
        if not progress_color:
            progress_color = ctk.ThemeManager.theme['CTkProgressBar']['progress_color'][1]
        
        self.progress = progress
        self.progress_color = progress_color
        self.base_color = self._fg_color
        self.show_progress = False  # Only show progress during processing
        
        # Store text content
        self.name_text = ""
        self.status_text = ""
        self.status_color = "lightgray"
        
        # Create a canvas to draw the progress background and text
        self.progress_canvas = tk.Canvas(self, highlightthickness=0)
        self.progress_canvas.place(x=0, y=0, relwidth=1, relheight=1)
        
        # Forward mouse events from canvas to frame for CTkToolTip functionality
        self.progress_canvas.bind("<Enter>", self._on_canvas_enter)
        self.progress_canvas.bind("<Leave>", self._on_canvas_leave)
        
        # Bind to configure event to redraw when size changes
        self.bind('<Configure>', self._on_configure)
        
        # Update the progress display
        self._update_progress_display()
    
    def destroy(self):
        """Override destroy to properly clean up scaling callbacks"""
        CTkScalingBaseClass.destroy(self)
        ctk.CTkFrame.destroy(self)
    
    def set_progress(self, progress, show_progress=True):
        """Set the progress value (0.0 to 1.0) and whether to show progress bar"""
        self.progress = max(0.0, min(1.0, progress))
        self.show_progress = show_progress
        self._update_progress_display()
    
    def set_name_text(self, text):
        """Set the name text to display"""
        self.name_text = text
        self._update_progress_display()
    
    def set_status_text(self, text, color="lightgray"):
        """Set the status text and color to display"""
        self.status_text = text
        self.status_color = color
        self._update_progress_display()
    
    def bind_click(self, callback):
        """Bind click event to the canvas"""
        self.progress_canvas.bind("<Button-1>", callback)
    
    def unbind_click(self):
        """Unbind click event from the canvas"""
        self.progress_canvas.unbind("<Button-1>")
    
    def configure_cursor(self, cursor):
        """Configure cursor for the canvas"""
        self.progress_canvas.configure(cursor=cursor)
            
    def _on_configure(self, event=None):
        """Handle resize events"""
        self._update_progress_display()
    
    def _get_scaled_font_size(self):
        """Calculate font size based on frame height and use CustomTkinter's scaling"""
        try:
            font = ctk.CTkFont()
            scaled_font = self._apply_font_scaling(font)
            return scaled_font[1]
        except:
            return 13  # Fallback
    
    def _on_canvas_enter(self, event):
        """Forward canvas Enter event to frame for CTkToolTip"""
        # Generate a synthetic Enter event for the frame
        self.event_generate("<Enter>")
    
    def _on_canvas_leave(self, event):
        """Forward canvas Leave event to frame for CTkToolTip"""
        # Generate a synthetic Leave event for the frame
        self.event_generate("<Leave>")
    
    def _update_progress_display(self):
        """Update the progress bar display and text"""
        if not self.progress_canvas.winfo_exists():
            return
            
        # Clear the canvas
        self.progress_canvas.delete("all")
        
        # Get canvas dimensions
        width = self.progress_canvas.winfo_width()
        height = self.progress_canvas.winfo_height()
        
        if width <= 1 or height <= 1:
            # Canvas not ready yet
            self.after(10, self._update_progress_display)
            return
        
        # Calculate button area width to avoid overlap (1 button = 30px + padding)
        # Reserve space for up to 3 buttons (X, ⟲/✔, ✔)
        button_area_width = 3 * self._apply_widget_scaling(30 + 5)
               
        # Draw base background
        base_color = self.base_color[1] if isinstance(self.base_color, tuple) else self.base_color
        self.progress_canvas.configure(bg=base_color)
        
        # Draw progress bar only if show_progress is True and there's progress
        if self.show_progress and self.progress > 0:
            progress_width = int((width - button_area_width) * self.progress)
            self.progress_canvas.create_rectangle(
                0, 0, progress_width, height,
                fill=self.progress_color,
                outline=""
            )
        
        # Calculate font size based on screen scaling
        font_size = self._get_scaled_font_size()
                
        # Draw text overlays
        if self.name_text:
            self.progress_canvas.create_text(
                10, height // 2,
                text=self.name_text,
                anchor="w",
                fill="lightgray",
                font=("", font_size)
            )
        
        if self.status_text:
            # Position status text to avoid button overlap
            status_x = width - button_area_width - self._apply_widget_scaling(5)
            self.progress_canvas.create_text(
                status_x, height // 2,
                text=self.status_text,
                anchor="e",
                fill=self.status_color,
                font=("", font_size)
            )

def _init_app_state(app):
    app._headless = False
    app.user_models_dir = Path(config_dir) / "whisper_models"
    app.user_models_dir.mkdir(exist_ok=True)
    app.remote_backends_dir = Path(config_dir) / "backends"
    remote_profiles = load_remote_profiles(app.remote_backends_dir)
    app.remote_backend_profiles = remote_profiles.profiles
    app.remote_backend_profile_errors = remote_profiles.errors
    whisper_models_readme = app.user_models_dir / "readme.txt"
    if not whisper_models_readme.exists():
        with open(whisper_models_readme, "w") as file:
            file.write('You can download custom Whisper-models for the transcription into this folder. \n'
                       'See here for more information: https://github.com/kaixxx/noScribe/wiki/Add-custom-Whisper-models-for-transcription')

    app.queue = TranscriptionQueue()
    app.audio_files_list = []
    app.transcript_files_list = []
    app.log_file = None
    app.cancel = False # if set to True, transcription will be canceled
    # If True, cancel only the currently running job (triggered from queue row "X")
    app._cancel_job_only = False
    app.current_progress = -1
    # Track background activity for robust shutdown
    app._worker_threads = []
    app._ffmpeg_proc = None
    app._shutting_down = False
    app._ui_thread_id = get_ident()
    app._ui_tasks = pyqueue.Queue()
    app._remote_model_refresh_in_progress = False
    app._remote_model_refresh_pending = False
    app._remote_models_refreshed_at = float('-inf')
    app._last_remote_refresh_errors = ()

    # Get a list of available Whisper models.
    tmp = transcription.WhisperModelManager(app.user_models_dir)
    app.local_whisper_models = tmp.get_installed_models()
    try:
        vad_threshold = float(get_config('voice_activity_detection_threshold', '0.5'))
    except (TypeError, ValueError):
        vad_threshold = 0.5
        config['voice_activity_detection_threshold'] = '0.5'
    app.worker_settings = LocalWorkerSettings(
        cpu_threads=int(number_threads),
        force_whisper_cpu=force_whisper_cpu,
        force_diarization_cpu=force_pyannote_cpu,
        vad_threshold=vad_threshold,
    )
    app.inference_backend = create_builtin_registry(
        whisper_models={
            name: str(model.path)
            for name, model in app.local_whisper_models.items()
        },
        settings=app.worker_settings,
        settings_dir=Path(config_dir) / "plugin-settings",
        nemotron_defaults=NemotronWorkerSettings(
            device='cpu' if force_nemotron_cpu else 'auto',
        ),
    )
    app.remote_backend_registration_errors = register_remote_profiles(
        app.inference_backend,
        app.remote_backend_profiles,
    )
    _update_transcription_model_catalog(app)


def _update_transcription_model_catalog(app) -> None:
    app.transcription_models = {
        str(model.ref): model
        for model in app.inference_backend.list_models("transcription")
    }
    app.transcription_model_options = app.inference_backend.model_options(
        "transcription"
    )
    app.transcription_model_labels = {
        str(model.ref): label
        for label, model in app.transcription_model_options.items()
    }


def _model_menu_values(app) -> list[str]:
    return [
        *app.transcription_model_options,
        '--------------------',
        t('label_add_custom_models'),
        t('label_manage_servers'),
    ]


def _prepare_model_menu(app, menu) -> None:
    """Retry remote discovery on every opening, before posting the native menu."""
    menu.configure(values=_model_menu_values(app))
    app.refresh_remote_models(force=True)


def _model_selection_label(app, preferred_ref: str | None) -> str | None:
    """Keep an available selection, otherwise prefer the bundled precise model."""
    for ref in (preferred_ref, str(ModelRef(LOCAL_WHISPER_BACKEND, "precise"))):
        if ref in app.transcription_model_labels:
            return app.transcription_model_labels[ref]
    return next(iter(app.transcription_model_options), None)


def _remote_backend_error_details(error) -> str:
    """Return the diagnostic form of a remote backend connection error."""
    return (
        f"Could not connect remote backend {error.profile.name!r}: "
        f"{error.message}"
    )


def _gui_error_message(error: BaseException, fallback: str | None = None) -> str:
    """Return a concise translated message without discarding diagnostics.

    Wrapping exceptions are common in the three processing phases, so inspect
    the complete exception chain before falling back to its technical text.
    """
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, InferenceWorkerError):
            message_id = current.user_message_id
            if message_id:
                return t(message_id, **current.user_message_params)
        current = current.__cause__ or current.__context__
    return fallback or str(error)


class App(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.protocol("WM_DELETE_WINDOW", self.on_closing)

        _init_app_state(self)
        self.after(20, self._drain_ui_tasks)

        # configure window
        self.title('noScribe - ' + t('app_header'))
        if platform.system() in ("Darwin", "Linux"):
            self.geometry(f"{1100}x{810}")
        else:
            self.geometry(f"{1100}x{735}")

        if platform.system() in ("Darwin", "Windows"):
            self.iconbitmap(impres.files("img") / "noScribeLogo.ico")
        if platform.system() == "Linux":
            self.iconphoto(
                True, tk.PhotoImage(file=impres.files("img") / "noScribeLogo.png")
            )

        # header
        self.frame_header = ctk.CTkFrame(self, height=100)
        self.frame_header.pack(padx=0, pady=0, anchor='nw', fill='x')

        self.frame_header_logo = ctk.CTkFrame(self.frame_header, fg_color='transparent')
        self.frame_header_logo.pack(anchor='w', side='left')

        # logo
        self.logo_label = ctk.CTkLabel(self.frame_header_logo, text="noScribe", font=ctk.CTkFont(size=42, weight="bold"))
        self.logo_label.pack(padx=20, pady=[40, 0], anchor='w')

        # sub header
        self.header_label = ctk.CTkLabel(self.frame_header_logo, text=t('app_header'), font=ctk.CTkFont(size=16, weight="bold"))
        self.header_label.pack(padx=20, pady=[0, 20], anchor='w')
        # graphic
        self.header_graphic = ctk.CTkImage(
            dark_image=Image.open(impres.files("img") / "graphic_sw.png"),
            size=(926,119)
        )
        self.header_graphic_label = ctk.CTkLabel(self.frame_header, image=self.header_graphic, text='')
        self.header_graphic_label.pack(anchor='ne', side='right', padx=[30,30])

        # main window
        self.frame_main = ctk.CTkFrame(self)
        self.frame_main.pack(padx=0, pady=0, anchor='nw', expand=True, fill='both')

        # create sidebar frame for options
        self.sidebar_frame = ctk.CTkFrame(self.frame_main, width=300, corner_radius=0, fg_color='transparent')
        self.sidebar_frame.pack(padx=0, pady=0, fill='y', expand=False, side='left')

        # create options scrollable frame
        self.scrollable_options = ctk.CTkScrollableFrame(self.sidebar_frame, width=300, corner_radius=0, fg_color='transparent')
        self.scrollable_options.pack(padx=0, pady=0, anchor='w', fill='both', expand=True)
        self.bind('<Configure>', self.on_resize) # Bind the configure event of options_frame to a check_scrollbar requirement function
        
        # input audio file
        self.label_audio_file = ctk.CTkLabel(self.scrollable_options, text=t('label_audio_file'))
        self.label_audio_file.pack(padx=20, pady=[20,0], anchor='w')

        self.frame_audio_file = ctk.CTkFrame(self.scrollable_options, width=260, height=33, corner_radius=8, border_width=2)
        self.frame_audio_file.pack(padx=20, pady=[0,10], anchor='w')

        self.button_audio_file_name = ctk.CTkButton(self.frame_audio_file, width=200, corner_radius=8, bg_color='transparent', 
                                                    fg_color='transparent', hover_color=self.frame_audio_file._bg_color, 
                                                    border_width=0, anchor='w',  
                                                    text=t('label_audio_file_name'), command=self.button_audio_file_event)
        self.button_audio_file_name.place(x=3, y=3)

        self.button_audio_file = ctk.CTkButton(self.frame_audio_file, width=45, height=29, text='📂', command=self.button_audio_file_event)
        self.button_audio_file.place(x=213, y=2)

        # input transcript file name
        self.label_transcript_file = ctk.CTkLabel(self.scrollable_options, text=t('label_transcript_file'))
        self.label_transcript_file.pack(padx=20, pady=[10,0], anchor='w')

        self.frame_transcript_file = ctk.CTkFrame(self.scrollable_options, width=260, height=33, corner_radius=8, border_width=2)
        self.frame_transcript_file.pack(padx=20, pady=[0,10], anchor='w')

        self.button_transcript_file_name = ctk.CTkButton(self.frame_transcript_file, width=200, corner_radius=8, bg_color='transparent', 
                                                    fg_color='transparent', hover_color=self.frame_transcript_file._bg_color, 
                                                    border_width=0, anchor='w',  
                                                    text=t('label_transcript_file_name'), command=self.button_transcript_file_event)
        self.button_transcript_file_name.place(x=3, y=3)

        self.button_transcript_file = ctk.CTkButton(self.frame_transcript_file, width=45, height=29, text='📂', command=self.button_transcript_file_event)
        self.button_transcript_file.place(x=213, y=2)

        # Options grid
        self.frame_options = ctk.CTkFrame(self.scrollable_options, width=250, fg_color='transparent')
        self.frame_options.pack_propagate(False)
        self.frame_options.pack(padx=20, pady=10, anchor='w', fill='x')

        # self.frame_options.grid_configure .resizable(width=False, height=True)
        self.frame_options.grid_columnconfigure(0, weight=1, minsize=0)
        self.frame_options.grid_columnconfigure(1, weight=0)

        # Start/stop
        self.label_start = ctk.CTkLabel(self.frame_options, text=t('label_start'))
        self.label_start.grid(column=0, row=0, sticky='w', pady=[0,5])

        self.entry_start = TimeEntry(self.frame_options, width=100)
        self.entry_start.grid(column='1', row='0', sticky='e', pady=[0,5])
        self.entry_start.insert(0, '00:00:00')

        self.label_stop = ctk.CTkLabel(self.frame_options, text=t('label_stop'))
        self.label_stop.grid(column=0, row=1, sticky='w', pady=[5,10])

        self.entry_stop = TimeEntry(self.frame_options, width=100)
        self.entry_stop.grid(column='1', row='1', sticky='e', pady=[5,10])

        # language
        self.label_language = ctk.CTkLabel(self.frame_options, text=t('label_language'))
        self.label_language.grid(column=0, row=2, sticky='w', pady=5)

        self.option_menu_language = ctk.CTkOptionMenu(self.frame_options, width=100, values=list(languages.keys()), dynamic_resizing=False)
        self.option_menu_language.grid(column=1, row=2, sticky='e', pady=5)
        last_language = get_config('last_language', 'auto')
        if last_language in languages.keys():
            self.option_menu_language.set(last_language)
        else:
            self.option_menu_language.set('Auto')
        
        # Whisper Model Selection   
        class CustomCTkOptionMenu(ctk.CTkOptionMenu):
            # Custom version that reads available models on drop down
            def __init__(self, noScribe_parent, master, width = 140, height = 28, corner_radius = None, bg_color = "transparent", fg_color = None, button_color = None, button_hover_color = None, text_color = None, text_color_disabled = None, dropdown_fg_color = None, dropdown_hover_color = None, dropdown_text_color = None, font = None, dropdown_font = None, values = None, variable = None, state = tk.NORMAL, hover = True, command = None, dynamic_resizing = True, anchor = "w", **kwargs):
                super().__init__(master, width, height, corner_radius, bg_color, fg_color, button_color, button_hover_color, text_color, text_color_disabled, dropdown_fg_color, dropdown_hover_color, dropdown_text_color, font, dropdown_font, values, variable, state, hover, command, dynamic_resizing, anchor, **kwargs)
                self.noScribe_parent = noScribe_parent
                self.old_value = ''

            def _clicked(self, event=0):
                self.old_value = self.get()
                _prepare_model_menu(self.noScribe_parent, self)
                super()._clicked(event)
                
            def _dropdown_callback(self, value: str):
                if value == '--------------------':
                    return
                if value == t('label_add_custom_models'):
                    # show custom model folder
                    path = self.noScribe_parent.user_models_dir
                    try:
                        os_type = platform.system()
                        if os_type == "Windows":
                            os.startfile(path)
                        elif os_type == "Darwin":
                            run(["open", path])
                        elif os_type == "Linux":
                            run(["xdg-open", path])
                        else:
                            raise OSError(f"Unsupported operating system: {os_type}")
                    except Exception as e:
                        self.noScribe_parent.logn(f"Failed to open folder: {e}")
                elif value == t('label_manage_servers'):
                    self.noScribe_parent.open_server_manager()
                else:
                    super()._dropdown_callback(value)
        
        self.label_whisper_model = ctk.CTkLabel(self.frame_options, text=t('label_whisper_model'))
        self.label_whisper_model.grid(column=0, row=3, sticky='w', pady=5)

        self.option_menu_whisper_model = CustomCTkOptionMenu(self, 
                                                       self.frame_options, 
                                                       width=100,
                                                       values=list(self.transcription_model_options.keys()),
                                                       dynamic_resizing=False)
        self.option_menu_whisper_model.grid(column=1, row=3, sticky='e', pady=5)
        last_whisper_model = str(_model_ref(get_config('last_whisper_model', 'precise')))
        selected_label = _model_selection_label(self, last_whisper_model)
        if selected_label is not None:
            self.option_menu_whisper_model.set(selected_label)

        # Mark pauses
        self.label_pause = ctk.CTkLabel(self.frame_options, text=t('label_pause'))
        self.label_pause.grid(column=0, row=4, sticky='w', pady=5)

        self.option_menu_pause = ctk.CTkOptionMenu(self.frame_options, width=100, values=PAUSE_OPTIONS)
        self.option_menu_pause.grid(column=1, row=4, sticky='e', pady=5)
        self.option_menu_pause.set(get_config('last_pause', '1sec+'))

        # Speaker Detection (Diarization)
        self.label_speaker = ctk.CTkLabel(self.frame_options, text=t('label_speaker'))
        self.label_speaker.grid(column=0, row=5, sticky='w', pady=5)

        self.option_menu_speaker = ctk.CTkOptionMenu(self.frame_options, width=100, values=['none', 'auto', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10'])
        self.option_menu_speaker.grid(column=1, row=5, sticky='e', pady=5)
        self.option_menu_speaker.set(get_config('last_speaker', 'auto'))

        # Speaker names: map the diarization labels (S00, S01, ...) to real
        # names, assigned in order of first appearance in the audio.
        self.label_speaker_names = ctk.CTkLabel(self.frame_options, text=t('label_speaker_names'))
        self.label_speaker_names.grid(column=0, row=6, sticky='w', pady=5)

        self.entry_speaker_names = ctk.CTkEntry(self.frame_options, width=100)
        self.entry_speaker_names.grid(column=1, row=6, sticky='e', pady=5)
        CTkToolTip(self.entry_speaker_names, text=t('tooltip_speaker_names'))
        # Wire the dropdown only now that the widgets it toggles exist, and run
        # it once to hide the names field if detection is off.
        self.option_menu_speaker.configure(command=self._on_speaker_detection_changed)
        self._on_speaker_detection_changed()

        # Overlapping Speech (Diarization)
        self.label_overlapping = ctk.CTkLabel(self.frame_options, text=t('label_overlapping'))
        self.label_overlapping.grid(column=0, row=7, sticky='w', pady=5)

        self.check_box_overlapping = ctk.CTkCheckBox(self.frame_options, text = '')
        self.check_box_overlapping.grid(column=1, row=7, sticky='e', pady=5)
        overlapping = config.get('last_overlapping', True)
        if overlapping:
            self.check_box_overlapping.select()
        else:
            self.check_box_overlapping.deselect()
            
        # Disfluencies
        self.label_disfluencies = ctk.CTkLabel(self.frame_options, text=t('label_disfluencies'))
        self.label_disfluencies.grid(column=0, row=8, sticky='w', pady=5)

        self.check_box_disfluencies = ctk.CTkCheckBox(self.frame_options, text = '')
        self.check_box_disfluencies.grid(column=1, row=8, sticky='e', pady=5)
        check_box_disfluencies = config.get('last_disfluencies', True)
        if check_box_disfluencies:
            self.check_box_disfluencies.select()
        else:
            self.check_box_disfluencies.deselect()

        # Timestamps in text
        self.label_timestamps = ctk.CTkLabel(self.frame_options, text=t('label_timestamps'))
        self.label_timestamps.grid(column=0, row=9, sticky='w', pady=5)

        self.check_box_timestamps = ctk.CTkCheckBox(self.frame_options, text = '')
        self.check_box_timestamps.grid(column=1, row=9, sticky='e', pady=5)
        check_box_timestamps = config.get('last_timestamps', False)
        if check_box_timestamps:
            self.check_box_timestamps.select()
        else:
            self.check_box_timestamps.deselect()

        # Start control: single CTkOptionMenu styled like a button
        # Create a container so we can show/hide as one control
        self.start_button_container = ctk.CTkFrame(self.sidebar_frame, fg_color='transparent')
        self.start_button_container.pack(padx=[30,30], pady=[20,30], expand=False, fill='x', anchor='sw')

        class StartActionOptionMenu(ctk.CTkOptionMenu):
            """A full-width option menu that looks like a button.
            - Left-click (main area) runs Start immediately.
            - Clicking the arrow opens a dropdown with 'Send to queue'.
            """
            def __init__(self, noScribe_parent, master, **kwargs):
                # Style to match CTkButton
                btn_theme = ctk.ThemeManager.theme.get('CTkButton', {})
                kwargs.setdefault('height', 42)
                kwargs.setdefault('dynamic_resizing', False)
                kwargs.setdefault('anchor', 'center')
                kwargs.setdefault('fg_color', btn_theme.get('fg_color'))
                kwargs.setdefault('button_color', btn_theme.get('hover_color'))
                kwargs.setdefault('button_hover_color', btn_theme.get('hover_color'))

                super().__init__(master, values=['Start'], **kwargs)
                self.noScribe_parent = noScribe_parent
                try:
                    self.set(t('start_button'))
                except Exception:
                    self.set('Start')
                # Bind click on the text label to run Start immediately
                try:
                    self._text_label.bind("<Button-1>", self._on_text_label_click)
                except Exception:
                    pass

            def _clicked(self, event=None):
                # Open dropdown with the single queue action for non-text-label clicks
                try:
                    self._values = [t('send_queue'), t('start_queue')]
                    self._dropdown_menu.configure(values=self._values)
                except Exception:
                    pass
                super()._clicked(event)

            def _dropdown_callback(self, value: str):
                if value == t('send_queue'):
                    try:
                        self.noScribe_parent.create_job(enqueue=True)
                    finally:
                        try:
                            self.set(t('start_button'))
                        except Exception:
                            self.set('Start')
                elif value == t('start_queue'):
                    try:
                        self.noScribe_parent.create_job(enqueue=False)
                    finally:
                        try:
                            self.set(t('start_button'))
                        except Exception:
                            self.set('Start')
                else:
                    super()._dropdown_callback(value)

            def _on_text_label_click(self, event):
                try:
                    self.noScribe_parent.create_job(enqueue=False)
                except Exception:
                    pass
                return "break"

        self.start_action_menu = StartActionOptionMenu(self, self.start_button_container)
        self.start_action_menu.pack(padx=[0,0], fill='x', expand=True)
        
        # create queue view and log textbox
        self.frame_right = ctk.CTkFrame(self.frame_main, corner_radius=0, fg_color='transparent')
        self.frame_right.pack(padx=0, pady=0, fill='both', expand=True, side='top')
        
        self.tabview = ctk.CTkTabview(self.frame_right, anchor="nw", border_width=0, fg_color='transparent', corner_radius=0)
        self.tabview.pack(padx=[10,30], pady=[0,30], fill='both', expand=True, side='top')
        self.tab_log = self.tabview.add(t("tab_log")) 
        self.tab_queue = self.tabview.add(t("tab_queue")) 
        self.tabview.set(t("tab_log"))  # set currently visible tab

        self.log_frame = ctk.CTkFrame(self.tab_log, fg_color='transparent', border_width=1, corner_radius=0)
        self.log_frame.pack(padx=0, pady=0, expand=True, fill='both')
        self.log_textbox = ctk.CTkTextbox(self.log_frame, wrap='word', state="disabled", font=("",16), text_color="lightgray", bg_color='transparent', fg_color='transparent')
        self.log_textbox.tag_config('highlight', foreground='darkorange')
        self.log_textbox.tag_config('error', foreground='yellow')
        self.log_textbox.pack(padx=5, pady=5, expand=True, fill='both')
        self.log_len = 0
        
        self.log_progress_frame = ctk.CTkFrame(self.log_frame, fg_color='transparent')
        self.log_progress_frame.pack(padx=10, pady=10, fill='x', expand=False, anchor='center') 
        self.log_edit_btn = ctk.CTkButton(
            self.log_progress_frame,
            text=t('editor_button'),
            width=100,
            fg_color=self.log_textbox._scrollbar_button_color,            
            command=lambda: self.launch_editor()
        )
        self.log_edit_btn.pack(side='right', padx=(0, 0), pady=0)
        self.log_stop_btn = ctk.CTkButton(
            self.log_progress_frame,
            text=t('stop_button'),
            fg_color='darkred',
            hover_color='darkred',
            width=100,
            state=ctk.DISABLED,
            command=lambda: self.on_queue_stop()
        )
        self.log_stop_btn.pack(side='right', padx=(0, 10), pady=0)

        self.log_progress_bar = ctk.CTkProgressBar(self.log_progress_frame, mode='determinate', fg_color="gray17")
        self.log_progress_bar.set(0)
        
        self.hyperlink = HyperlinkManager(self.log_textbox._textbox)

        # Queue table
        self.queue_frame = ctk.CTkFrame(self.tab_queue, fg_color='transparent', border_width=1, corner_radius=0)
        self.queue_frame.pack(padx=0, pady=0, expand=True, fill='both')        
        self.queue_frame = ctk.CTkFrame(self.queue_frame, fg_color='transparent')
        self.queue_frame.pack(padx=5, pady=5, fill='both', expand=True)
                
        # Scrollable frame for queue entries
        # Header row above the queue list: a clear-all "X" that visually
        # repeats the per-row X buttons below it (right padding compensates
        # for the scrollbar next to the rows)
        self.queue_header_frame = ctk.CTkFrame(self.queue_frame, fg_color='transparent')
        self.queue_header_frame.pack(fill='x', padx=0, pady=(0, 2))
        self.queue_clear_btn = ctk.CTkButton(
            self.queue_header_frame,
            text='X',
            width=24,
            height=20,
            fg_color=ctk.ThemeManager.theme['CTkScrollbar']['button_color'],
            hover_color='darkred',
            command=self.on_queue_clear
        )
        self.queue_clear_btn.pack(side='right', padx=(0, 26), pady=(4, 0))
        CTkToolTip(self.queue_clear_btn, text=t('queue_clear_tt'))

        self.queue_scrollable = ctk.CTkScrollableFrame(self.queue_frame, bg_color='transparent', fg_color='transparent')
        self.queue_scrollable.pack(fill='both', expand=True, padx=0, pady=(0, 0))

        # Controls row at the bottom of the queue tab
        self.queue_controls_frame = ctk.CTkFrame(self.queue_frame, fg_color='transparent')
        self.queue_controls_frame.pack(fill='x', side='bottom', padx=0, pady=(0, 0))

        self.queue_edit_btn = ctk.CTkButton(
            self.queue_controls_frame,
            text=t('editor_button'),
            width=100,
            fg_color=self.log_textbox._scrollbar_button_color,            
            command=lambda: self.launch_editor()
        )
        self.queue_edit_btn.pack(side='right', padx=(0, 5), pady=5)

        self.queue_stop_btn = ctk.CTkButton(
            self.queue_controls_frame,
            text=t('stop_button'),
            fg_color='darkred',
            hover_color='darkred',
            width=100,
            command=lambda: self.on_queue_stop()
        )
        self.queue_stop_btn.pack(side='right', padx=(0, 10), pady=5)

        self.queue_run_btn = ctk.CTkButton(
            self.queue_controls_frame,
            text=t('queue_run_button'),
            width=100,
            command=lambda: self.on_queue_run()
        )
        self.queue_run_btn.pack(side='right', padx=(0, 10), pady=5)

        # Mapping for diff-based queue rows (job_key -> widgets)
        self.queue_row_widgets = {}

        self.update_queue_table()

        self.update_scrollbar_visibility()
        
        self.logn(t('welcome_message'), 'highlight')
        self.log(t('welcome_credits', v=app_version, y=app_year))
        self.logn('https://github.com/kaixxx/noScribe', link='https://github.com/kaixxx/noScribe#readme')
        self.logn(t('welcome_instructions'))
        if config_error:
            self.logn(config_error, 'error')
        for error in self.remote_backend_profile_errors:
            self.logn(
                f"Could not load remote backend profile {error.path.name!r}: "
                f"{error.message}",
                'error',
            )
        for error in self.remote_backend_registration_errors:
            print(_remote_backend_error_details(error), file=sys.stderr)
            self.logn(
                t('err_remote_backend_connection', name=error.profile.name),
                'error',
                where='screen',
            )
        
        # check for new releases
        if get_config_flag('check_for_update', True):
            try:
                latest_release = json.loads(urllib.request.urlopen(
                    urllib.request.Request('https://api.github.com/repos/kaixxx/noScribe/releases/latest',
                    headers={'Accept': 'application/vnd.github.v3+json'},),
                    timeout=2).read())
                latest_release_version = str(latest_release['tag_name']).lstrip('v')
                if version_higher(latest_release_version, app_version, subversion_level=1) == 1:
                    # Only major release changes like 0.6 ->_0.7 (subversion_level 1) are indicated in the
                    # UI, not smaller subversion like 0.7.3 -> 0.7.4
                    self.logn(t('new_release', v=latest_release_version), 'highlight')
                    self.logn(str(latest_release['body'])) # release info
                    self.log(t('new_release_download'))
                    self.logn(str(latest_release['html_url']), link=str(latest_release['html_url']))
                    self.logn()
            except:
                pass
            
    # Events and Methods

    def _dispatch_ui(self, callback):
        """Run Tk work on the thread that created the application."""
        if getattr(self, '_headless', False) or get_ident() == self._ui_thread_id:
            callback()
        elif not self._shutting_down:
            self._ui_tasks.put(callback)

    def _drain_ui_tasks(self):
        if self._shutting_down:
            return
        while True:
            try:
                callback = self._ui_tasks.get_nowait()
            except pyqueue.Empty:
                break
            try:
                callback()
            except Exception:
                logger.exception("Error handling a UI task")
        self.after(20, self._drain_ui_tasks)

    def refresh_remote_models(self, *, force: bool = False) -> None:
        """Refresh remote model catalogs without blocking the Tk event loop."""
        now = time.monotonic()
        if self._remote_model_refresh_in_progress:
            if force:
                self._remote_model_refresh_pending = True
            return
        if (
            self.inference_backend.busy
            or (not force and now - self._remote_models_refreshed_at
                < REMOTE_MODEL_REFRESH_SECONDS)
        ):
            return
        self._remote_model_refresh_in_progress = True

        def refresh() -> None:
            refresh_failure = None
            try:
                errors = sync_remote_profiles(
                    self.inference_backend, self.remote_backend_profiles
                )
            except Exception as error:
                errors = ()
                refresh_failure = error
                print(
                    f"Could not synchronize remote backends: {error}",
                    file=sys.stderr,
                )

            def apply() -> None:
                # The user may have selected another model during discovery.
                selected = self.transcription_model_options.get(
                    self.option_menu_whisper_model.get()
                )
                selected_ref = str(selected.ref) if selected is not None else None
                self._remote_model_refresh_in_progress = False
                self._remote_models_refreshed_at = time.monotonic()
                self.remote_backend_registration_errors = errors
                _update_transcription_model_catalog(self)

                menu_values = _model_menu_values(self)
                self.option_menu_whisper_model.configure(values=menu_values)
                selected_label = _model_selection_label(self, selected_ref)
                if selected_label is not None:
                    self.option_menu_whisper_model.set(selected_label)

                error_keys = tuple(
                    (error.profile.id, error.message) for error in errors
                )
                if error_keys != self._last_remote_refresh_errors:
                    for error in errors:
                        print(_remote_backend_error_details(error), file=sys.stderr)
                        self.logn(
                            t(
                                'err_remote_backend_connection',
                                name=error.profile.name,
                            ),
                            'error',
                            where='screen',
                        )
                    self._last_remote_refresh_errors = error_keys
                if refresh_failure is not None:
                    self.logn(t('err_remote_backend_refresh'), 'error', where='screen')
                try:
                    self._worker_threads.remove(worker)
                except ValueError:
                    pass
                if self._remote_model_refresh_pending:
                    self._remote_model_refresh_pending = False
                    self.after(0, lambda: self.refresh_remote_models(force=True))

            self._dispatch_ui(apply)

        worker = Thread(target=refresh, daemon=True)
        self._worker_threads.append(worker)
        worker.start()

    def open_server_manager(self) -> None:
        """Open the editor for independently stored remote server profiles."""
        if _backend_configuration_busy(self):
            tk.messagebox.showerror(
                title='noScribe', message=t('server_manager_busy')
            )
            return
        existing_dialog = getattr(self, '_server_manager_dialog', None)
        if existing_dialog is not None and existing_dialog.winfo_exists():
            existing_dialog.focus()
            return

        dlg = ctk.CTkToplevel(self)
        self._server_manager_dialog = dlg
        dlg.title(t('server_manager_title'))
        dlg.geometry('780x440')
        dlg.minsize(720, 400)
        dlg.transient(self)
        dlg.grid_columnconfigure(0, weight=0)
        dlg.grid_columnconfigure(1, weight=1)
        dlg.grid_rowconfigure(0, weight=1)

        left = ctk.CTkFrame(dlg, width=240)
        left.grid(row=0, column=0, padx=(15, 8), pady=15, sticky='nsew')
        left.grid_propagate(False)
        left.grid_rowconfigure(1, weight=1)
        left.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            left, text=t('server_manager_profiles'), anchor='w'
        ).grid(row=0, column=0, columnspan=2, padx=10, pady=(10, 5), sticky='ew')
        # Native Tk widgets do not observe CustomTkinter's widget scaling.
        # Apply the current CTk font scaling explicitly so the profile list
        # matches the labels and entries on high-DPI displays.
        try:
            profile_list_font = left._apply_font_scaling(ctk.CTkFont())
        except Exception:
            profile_list_font = ('TkDefaultFont', -26)
        profile_list = tk.Listbox(
            left,
            exportselection=False,
            borderwidth=0,
            highlightthickness=0,
            activestyle='none',
            font=profile_list_font,
            bg='#2b2b2b',
            fg='#f2f2f2',
            selectbackground='#1f6aa5',
            selectforeground='white',
        )
        profile_list.grid(
            row=1, column=0, columnspan=2, padx=10, pady=5, sticky='nsew'
        )

        right = ctk.CTkFrame(dlg)
        right.grid(row=0, column=1, padx=(8, 15), pady=15, sticky='nsew')
        right.grid_columnconfigure(1, weight=1)

        fields = {}
        for row, (key, label_key) in enumerate((
            ('name', 'server_manager_name'),
            ('url', 'server_manager_url'),
            ('api_key', 'server_manager_api_key'),
        )):
            ctk.CTkLabel(right, text=t(label_key), anchor='w').grid(
                row=row, column=0, padx=(15, 10), pady=(18 if row == 0 else 8, 4),
                sticky='w',
            )
            entry = ctk.CTkEntry(right)
            entry.grid(
                row=row, column=1, padx=(0, 15), pady=(18 if row == 0 else 8, 4),
                sticky='ew',
            )
            fields[key] = entry

        enabled_var = tk.BooleanVar(value=True)
        enabled_checkbox = ctk.CTkCheckBox(
            right,
            text=t('server_manager_enabled'),
            variable=enabled_var,
            onvalue=True,
            offvalue=False,
        )
        enabled_checkbox.grid(
            row=3, column=1, padx=(0, 15), pady=(12, 8), sticky='w'
        )

        status_label = ctk.CTkLabel(
            right, text='', anchor='w', justify='left', wraplength=430
        )
        status_label.grid(
            row=4, column=0, columnspan=2, padx=15, pady=(12, 5), sticky='ew'
        )
        right.grid_rowconfigure(4, weight=1)

        current_id: str | None = None
        visible_profiles: list[RemoteBackendProfile] = []
        form_dirty = False
        changing_form = False

        def profile_by_id(profile_id: str | None):
            return next(
                (profile for profile in self.remote_backend_profiles
                 if profile.id == profile_id),
                None,
            )

        def set_entry(entry, value: str) -> None:
            entry.delete(0, tk.END)
            entry.insert(0, value)

        def show_profile(profile: RemoteBackendProfile | None) -> None:
            nonlocal current_id, form_dirty, changing_form
            changing_form = True
            current_id = profile.id if profile is not None else None
            set_entry(fields['name'], profile.name if profile else '')
            set_entry(fields['url'], profile.url if profile else '')
            set_entry(fields['api_key'], profile.api_key if profile else '')
            enabled_var.set(profile.enabled if profile else True)
            changing_form = False
            form_dirty = False
            status_label.configure(text='')
            fields['name'].focus()

        def refresh_list(selected_id: str | None = None) -> None:
            nonlocal visible_profiles
            visible_profiles = sorted(
                self.remote_backend_profiles,
                key=lambda profile: profile.name.casefold(),
            )
            profile_list.delete(0, tk.END)
            selected_index = None
            for index, profile in enumerate(visible_profiles):
                suffix = '' if profile.enabled else t('server_manager_disabled_suffix')
                profile_list.insert(tk.END, f'{profile.name}{suffix}')
                if profile.id == selected_id:
                    selected_index = index
            if selected_index is not None:
                profile_list.selection_set(selected_index)
                profile_list.see(selected_index)

        def candidate_from_form() -> RemoteBackendProfile:
            existing = profile_by_id(current_id)
            name = fields['name'].get().strip()
            profile_id = (
                existing.id if existing is not None
                else new_remote_profile_id(
                    name,
                    {
                        manifest.id
                        for manifest in self.inference_backend.list_plugins()
                    } | {
                        profile.id for profile in self.remote_backend_profiles
                    },
                )
            )
            return RemoteBackendProfile.from_mapping({
                'schema_version': REMOTE_PROFILE_SCHEMA_VERSION,
                'id': profile_id,
                'name': name,
                'driver': NOSCRIBE_HTTP_DRIVER,
                'enabled': bool(enabled_var.get()),
                'url': fields['url'].get().strip(),
                'api_key': fields['api_key'].get().strip(),
            }, source=existing.source if existing is not None else None)

        def mark_dirty(_event=None) -> None:
            nonlocal form_dirty
            if not changing_form:
                form_dirty = True

        def update_list_label(profile: RemoteBackendProfile) -> None:
            for index, value in enumerate(visible_profiles):
                if value.id != profile.id:
                    continue
                visible_profiles[index] = profile
                suffix = (
                    '' if profile.enabled
                    else t('server_manager_disabled_suffix')
                )
                profile_list.delete(index)
                profile_list.insert(index, f'{profile.name}{suffix}')
                profile_list.selection_set(index)
                return

        def persist_profile(*, show_error: bool) -> bool:
            nonlocal current_id, form_dirty
            if not form_dirty:
                return True
            if _backend_configuration_busy(self):
                message = t('server_manager_busy')
                status_label.configure(text=message)
                if show_error:
                    tk.messagebox.showerror(
                        title='noScribe', message=message, parent=dlg
                    )
                return False
            try:
                candidate = candidate_from_form()
            except (OSError, ValueError) as error:
                message = str(error)
                status_label.configure(text=message)
                if show_error:
                    tk.messagebox.showerror(
                        title='noScribe', message=message, parent=dlg
                    )
                return False
            existing = profile_by_id(current_id)
            if existing == candidate:
                form_dirty = False
                return True
            try:
                profile = save_remote_profile(
                    self.remote_backends_dir, candidate
                )
            except OSError as error:
                message = str(error)
                status_label.configure(text=message)
                if show_error:
                    tk.messagebox.showerror(
                        title='noScribe', message=message, parent=dlg
                    )
                return False
            profiles = [
                value for value in self.remote_backend_profiles
                if value.id != profile.id
            ]
            profiles.append(profile)
            self.remote_backend_profiles = tuple(profiles)
            was_new = current_id is None
            current_id = profile.id
            form_dirty = False
            if was_new:
                dlg.after_idle(
                    lambda saved_id=profile.id: (
                        refresh_list(saved_id)
                        if current_id == saved_id and dlg.winfo_exists()
                        else None
                    )
                )
            else:
                for index, value in enumerate(visible_profiles):
                    if value.id == profile.id:
                        visible_profiles[index] = profile
                        break
                # Do not rewrite Listbox rows inside a FocusOut event: the
                # focus may be moving to another profile and mutating the
                # selection here would swallow that click.
                dlg.after_idle(
                    lambda saved=profile: (
                        update_list_label(saved)
                        if current_id == saved.id and dlg.winfo_exists()
                        else None
                    )
                )
            status_label.configure(text=t('server_manager_saved'))
            self.refresh_remote_models(force=True)
            return True

        def save_on_focus_out(_event=None) -> None:
            persist_profile(show_error=False)

        def selected(_event=None) -> None:
            selection = profile_list.curselection()
            if not selection:
                return
            target_id = visible_profiles[selection[0]].id
            if target_id == current_id:
                return
            if not persist_profile(show_error=True):
                refresh_list(current_id)
                return
            target = profile_by_id(target_id)
            if target is not None:
                refresh_list(target.id)
                show_profile(target)

        def add_profile() -> None:
            if not persist_profile(show_error=True):
                refresh_list(current_id)
                return
            profile_list.selection_clear(0, tk.END)
            show_profile(None)

        def remove_profile() -> None:
            nonlocal current_id
            profile = profile_by_id(current_id)
            if profile is None:
                return
            if _backend_configuration_busy(self):
                tk.messagebox.showerror(
                    title='noScribe', message=t('server_manager_busy'), parent=dlg
                )
                return
            if not tk.messagebox.askyesno(
                title='noScribe',
                message=t('server_manager_delete_confirm', name=profile.name),
                parent=dlg,
            ):
                return
            try:
                delete_remote_profile(self.remote_backends_dir, profile)
            except (OSError, ValueError) as error:
                tk.messagebox.showerror(
                    title='noScribe', message=str(error), parent=dlg
                )
                return
            self.remote_backend_profiles = tuple(
                value for value in self.remote_backend_profiles
                if value.id != profile.id
            )
            current_id = None
            refresh_list()
            show_profile(None)
            status_label.configure(text=t('server_manager_deleted'))
            self.refresh_remote_models(force=True)

        def test_connection() -> None:
            if _backend_configuration_busy(self):
                tk.messagebox.showerror(
                    title='noScribe', message=t('server_manager_busy'), parent=dlg
                )
                return
            try:
                profile = candidate_from_form()
            except ValueError as error:
                tk.messagebox.showerror(
                    title='noScribe', message=str(error), parent=dlg
                )
                return
            test_button.configure(state=tk.DISABLED)
            status_label.configure(text=t('server_manager_testing'))

            def run_test() -> None:
                plugin = None
                try:
                    plugin = RemoteHttpPlugin(profile)
                    count = len(plugin.list_models())
                    error = None
                except Exception as caught:
                    count = 0
                    error = caught
                    print(
                        f"Could not test remote backend {profile.name!r}: {caught}",
                        file=sys.stderr,
                    )
                finally:
                    if plugin is not None:
                        plugin.close()

                def finish_test() -> None:
                    try:
                        self._worker_threads.remove(worker)
                    except ValueError:
                        pass
                    if not dlg.winfo_exists():
                        return
                    test_button.configure(state=tk.NORMAL)
                    status_label.configure(
                        text=(
                            t('server_manager_test_ok', count=count)
                            if error is None
                            else t('server_manager_test_failed', error=str(error))
                        )
                    )

                self._dispatch_ui(finish_test)

            worker = Thread(target=run_test, daemon=True)
            self._worker_threads.append(worker)
            worker.start()

        for entry in fields.values():
            entry.bind('<KeyRelease>', mark_dirty, add='+')
            entry.bind('<FocusOut>', save_on_focus_out, add='+')

        def enabled_changed() -> None:
            mark_dirty()
            persist_profile(show_error=True)

        enabled_checkbox.configure(command=enabled_changed)

        ctk.CTkButton(left, text='+', width=42, command=add_profile).grid(
            row=2, column=0, padx=(10, 4), pady=(5, 10), sticky='w'
        )
        ctk.CTkButton(
            left,
            text=t('server_manager_delete'),
            width=100,
            fg_color='#8b2f2f',
            hover_color='#6f2525',
            command=remove_profile,
        ).grid(row=2, column=1, padx=(4, 10), pady=(5, 10), sticky='e')

        actions = ctk.CTkFrame(right, fg_color='transparent')
        actions.grid(row=5, column=0, columnspan=2, padx=15, pady=15, sticky='e')
        test_button = ctk.CTkButton(
            actions,
            text=t('server_manager_test'),
            width=120,
            command=test_connection,
        )
        test_button.pack(side='left', padx=(0, 8))

        def close_dialog() -> None:
            if not persist_profile(show_error=True):
                return
            self._server_manager_dialog = None
            dlg.grab_release()
            dlg.destroy()

        ctk.CTkButton(
            actions,
            text=t('server_manager_close'),
            width=100,
            command=close_dialog,
        ).pack(side='left')

        profile_list.bind('<<ListboxSelect>>', selected)
        dlg.protocol('WM_DELETE_WINDOW', close_dialog)
        refresh_list()
        if visible_profiles:
            profile_list.selection_set(0)
            show_profile(visible_profiles[0])
        else:
            show_profile(None)
        dlg.grab_set()
        dlg.focus()

    def on_whisper_model_selected(self, value):
        print(self.option_menu_whisper_model.old_value)
        print(value)
        
    def on_resize(self, event):
        self.update_scrollbar_visibility()

    def update_scrollbar_visibility(self):
        # Get the size of the scroll region and current canvas size
        canvas = self.scrollable_options._parent_canvas  
        scroll_region_height = canvas.bbox("all")[3]
        canvas_height = canvas.winfo_height()        
        
        scrollbar = self.scrollable_options._scrollbar

        if scroll_region_height > canvas_height:
            scrollbar.grid()
        else:
            scrollbar.grid_remove()  # Hide the scrollbar if not needed    
                        
    def update_queue_table(self):
        """Update the queue table by diffing: update existing rows, add new ones, remove missing."""
        if getattr(self, '_headless', False):
            return
        if get_ident() != self._ui_thread_id:
            self._dispatch_ui(self.update_queue_table)
            return
        current_keys = []
        for i in range(len(self.queue.jobs)):
            job = self.queue.jobs[i]
            job_key = id(job)
            current_keys.append(job_key)

            # Compute display values
            audio_name = os.path.basename(job.audio_file) if job.audio_file else "No file"
            status_color = "lightgray"
            job_tooltip = ''
            if job.status == JobStatus.WAITING:
                status_color = "gray"
                job_tooltip = t('job_tt_waiting')
            elif job.status in [JobStatus.AUDIO_CONVERSION, JobStatus.WAITING_FOR_SERVER, JobStatus.SPEAKER_IDENTIFICATION, JobStatus.TRANSCRIPTION]:
                status_color = "orange"
                audio_name = '\u23F5 ' + audio_name
                job_tooltip = t('job_tt_running')
            elif job.status == JobStatus.CANCELING:
                status_color = "yellow"
                audio_name = '\u23F5 ' + audio_name
                job_tooltip = t('job_tt_canceling')
            elif job.status == JobStatus.CANCELED:
                status_color = "yellow"
                job_tooltip = t('job_tt_canceled')
            elif job.status == JobStatus.FINISHED:
                status_color = "lightgreen"
                job_tooltip = t('job_tt_finished')
            elif job.status == JobStatus.ERROR:
                status_color = "yellow"
                msg = job.error_message if job.error_message else ''
                job_tooltip = t('job_tt_error', error_msg=msg)

            # Append a real, concise summary of the job's options
            try:
                model_name = transcription_model_name(
                    self.transcription_model_labels, job.transcription_model
                )
                job_tooltip += '\n\n' + format_job_summary(job, model_name)
            except Exception:
                pass

            status_text = t(str(job.status.value))
            
            btn_color = ctk.ThemeManager.theme['CTkScrollbar']['button_color']

            if hasattr(self, 'queue_row_widgets') and job_key in self.queue_row_widgets:
                # Update existing row
                row = self.queue_row_widgets[job_key]
                # Update text directly on the JobEntryFrame canvas
                row['frame'].set_name_text(audio_name)
                row['frame'].set_status_text(status_text, status_color)
                
                # Update progress bar visibility based on job status
                is_processing = job.status in [JobStatus.AUDIO_CONVERSION, JobStatus.WAITING_FOR_SERVER, JobStatus.SPEAKER_IDENTIFICATION, JobStatus.TRANSCRIPTION]
                if is_processing:
                    row['frame'].set_progress(job.progress, show_progress=True)
                else:
                    row['frame'].set_progress(0.0, show_progress=False)

                # Add repeat button for status ERROR and CANCELED only
                try:
                    if job.status in [JobStatus.ERROR, JobStatus.CANCELED]:
                        if 'repeat_btn' not in row or row['repeat_btn'] is None:
                            repeat_btn = ctk.CTkButton(
                                row['frame'],
                                text='⟲',
                                width=24,
                                height=20,
                                fg_color=btn_color,
                                hover_color='darkred',
                                command=lambda j=job: self._on_queue_row_repeat(j)
                            )
                            repeat_btn.pack(side='right', padx=(0, 4), pady=5)
                            row['repeat_btn'] = repeat_btn
                            row['repeat_tt'] = CTkToolTip(repeat_btn, text=t('queue_tt_repeat_job')) 
                        else:
                            if not row['repeat_btn'].winfo_ismapped():
                                row['repeat_btn'].pack(side='right', padx=(0, 4), pady=2)
                            row['repeat_btn'].configure(state=ctk.NORMAL, command=lambda j=job: self._on_queue_row_repeat(j))
                    else:
                        # hide the repeat button if it exists for other states
                        if 'repeat_btn' in row and row['repeat_btn'] is not None:
                            if row['repeat_btn'].winfo_ismapped():
                                row['repeat_btn'].pack_forget()
                except Exception:
                    pass

                # Cancel button for running jobs
                if 'cancel_btn' in row and row['cancel_btn'] is not None:
                    try:
                        row['cancel_btn'].configure(command=lambda j=job: self._on_queue_row_action(j))
                        # Color: red if running, gray otherwise
                        if job.status in [JobStatus.AUDIO_CONVERSION, JobStatus.WAITING_FOR_SERVER, JobStatus.SPEAKER_IDENTIFICATION, JobStatus.TRANSCRIPTION]:
                            row['cancel_btn'].configure(fg_color='darkred', hover_color='darkred')
                        else:
                            row['cancel_btn'].configure(fg_color=btn_color, hover_color='darkred')
                        # Make sure it is visible
                        if not row['cancel_btn'].winfo_ismapped():
                            row['cancel_btn'].pack(side='right', padx=(0, 6), pady=2)
                        # Update tooltip on the X button to reflect current status
                        if job.status == JobStatus.WAITING:
                            cancel_tt_text = t('queue_tt_remove_waiting')
                        elif job.status in [JobStatus.AUDIO_CONVERSION, JobStatus.WAITING_FOR_SERVER, JobStatus.SPEAKER_IDENTIFICATION, JobStatus.TRANSCRIPTION, JobStatus.CANCELING]:
                            cancel_tt_text = t('queue_tt_remove_entry')
                        else:
                            cancel_tt_text = t('queue_tt_remove_entry')
                        if 'cancel_tt' in row and row['cancel_tt'] is not None:
                            try:
                                row['cancel_tt'].set_text(cancel_tt_text)
                            except Exception:
                                pass
                    except Exception:
                        pass

                # Add "open partial" button for failed jobs with partial HTML transcript
                try:
                    if job.status in [JobStatus.ERROR, JobStatus.CANCELED] and getattr(job, 'has_partial_transcript', False):
                        if 'partial_btn' not in row or row['partial_btn'] is None:
                            partial_btn = ctk.CTkButton(
                                row['frame'],
                                text='✔',
                                width=24,
                                height=20,
                                fg_color=btn_color,
                                hover_color='darkred',
                                command=lambda j=job: self._on_queue_row_open_partial(j)
                            )
                            partial_btn.pack(side='right', padx=(0, 4), pady=5)
                            row['partial_btn'] = partial_btn
                            row['partial_tt'] = CTkToolTip(partial_btn, text=t('queue_tt_open_partial_job')) 
                        else:
                            if not row['partial_btn'].winfo_ismapped():
                                row['partial_btn'].pack(side='right', padx=(0, 4), pady=2)
                            row['partial_btn'].configure(state=ctk.NORMAL, command=lambda j=job: self._on_queue_row_open_partial(j))
                    else:
                        # hide the partial button otherwise
                        if 'partial_btn' in row and row['partial_btn'] is not None and row['partial_btn'].winfo_ismapped():
                            row['partial_btn'].pack_forget()
                except Exception:
                    pass

                # Add edit button for finished jobs
                try:
                    if job.status == JobStatus.FINISHED:
                        if 'edit_btn' not in row or row['edit_btn'] is None:
                            edit_btn = ctk.CTkButton(
                                row['frame'],
                                text='✔',
                                width=24,
                                height=20,
                                fg_color=btn_color,
                                hover_color='darkred',
                                command=lambda j=job: self._on_queue_row_edit(j)
                            )
                            edit_btn.pack(side='right', padx=(0, 4), pady=5)
                            row['edit_btn'] = edit_btn
                            row['edit_tt'] = CTkToolTip(edit_btn, text=t('queue_tt_edit_job')) 
                        else:
                            if not row['edit_btn'].winfo_ismapped():
                                row['edit_btn'].pack(side='right', padx=(0, 4), pady=2)
                            row['edit_btn'].configure(state=ctk.NORMAL, command=lambda j=job: self._on_queue_row_edit(j))
                    else:
                        # hide the edit button if it exists for other states
                        if 'edit_btn' in row and row['edit_btn'] is not None:
                            if row['edit_btn'].winfo_ismapped():
                                row['edit_btn'].pack_forget()
                except Exception:
                    pass

                row['status'] = job.status
                row['tooltip_text'] = job_tooltip
                # Update tooltip messages if available
                if 'tooltips' in row:
                    for tt in row['tooltips']:
                        tt.set_text(job_tooltip)
            else:
                # Create new row with progress bar background
                fg_color = ctk.ThemeManager.theme['CTkSegmentedButton']['unselected_color'][1]
                entry_frame = JobEntryFrame(self.queue_scrollable, progress=job.progress, progress_color=None, fg_color=fg_color)
                entry_frame.pack(fill='x', padx=(0, 5), pady=2)
                
                # Set the text directly on the JobEntryFrame canvas
                entry_frame.set_name_text(audio_name)
                entry_frame.set_status_text(status_text, status_color)
                
                # Set progress bar visibility based on job status
                is_processing = job.status in [JobStatus.AUDIO_CONVERSION, JobStatus.WAITING_FOR_SERVER, JobStatus.SPEAKER_IDENTIFICATION, JobStatus.TRANSCRIPTION]
                if is_processing:
                    entry_frame.set_progress(job.progress, show_progress=True)
                else:
                    entry_frame.set_progress(0.0, show_progress=False)

                # Add small action buttons to job row
                # X Button
                cancel_btn = ctk.CTkButton(
                    entry_frame,
                    text='X',
                    width=24,
                    height=20,
                    fg_color=('darkred' if job.status in [JobStatus.AUDIO_CONVERSION, JobStatus.WAITING_FOR_SERVER, JobStatus.SPEAKER_IDENTIFICATION, JobStatus.TRANSCRIPTION] else btn_color),
                    hover_color=('darkred'),
                    command=lambda j=job: self._on_queue_row_action(j)
                )
                cancel_btn.pack(side='right', padx=(0, 6), pady=5)   
                # Tooltip for X button per status
                if job.status == JobStatus.WAITING:
                    cancel_tt_text = t('queue_tt_remove_waiting')
                elif job.status in [JobStatus.AUDIO_CONVERSION, JobStatus.WAITING_FOR_SERVER, JobStatus.SPEAKER_IDENTIFICATION, JobStatus.TRANSCRIPTION]:
                    cancel_tt_text = t('queue_tt_cancel_running')
                else:
                    cancel_tt_text = t('queue_tt_remove_entry')
                cancel_tt = CTkToolTip(cancel_btn, text=cancel_tt_text)
                
                # Repeat button (job status canceled or error only)                               
                repeat_btn = None
                repeat_tt = None
                if job.status in [JobStatus.ERROR, JobStatus.CANCELED]:
                    repeat_btn = ctk.CTkButton(
                        entry_frame,
                        text='⟲',
                        width=24,
                        height=20,
                        fg_color=btn_color,
                        hover_color=('darkred'),
                        command=lambda j=job: self._on_queue_row_repeat(j)
                    )
                    repeat_btn.pack(side='right', padx=(0, 4), pady=5)
                    repeat_tt = CTkToolTip(repeat_btn, text=t('queue_tt_repeat_job'))

                # Open partial button (failed job with partial transcript, HTML only)
                partial_btn = None
                partial_tt = None
                if job.status in [JobStatus.ERROR, JobStatus.CANCELED] and getattr(job, 'has_partial_transcript', False):
                    partial_btn = ctk.CTkButton(
                        entry_frame,
                        text='✔',
                        width=24,
                        height=20,
                        fg_color=btn_color,
                        hover_color='darkred',
                        command=lambda j=job: self._on_queue_row_open_partial(j)
                    )
                    partial_btn.pack(side='right', padx=(0, 4), pady=5)
                    partial_tt = CTkToolTip(partial_btn, text=t('queue_tt_open_partial_job'))

                # Edit button (finished jobs only)
                edit_btn = None
                edit_tt = None
                if job.status == JobStatus.FINISHED:
                    edit_btn = ctk.CTkButton(
                        entry_frame,
                        text='✔',
                        width=24,
                        height=20,
                        fg_color=btn_color,
                        hover_color='darkred',
                        command=lambda j=job: self._on_queue_row_edit(j)
                    )
                    edit_btn.pack(side='right', padx=(0, 4), pady=5)
                    edit_tt = CTkToolTip(edit_btn, text=t('queue_tt_edit_job'))                 

                # Row tooltip (create once per row)
                tt_frame = CTkToolTip(entry_frame, text=job_tooltip) #, bg_color='gray')

                if not hasattr(self, 'queue_row_widgets'):
                    self.queue_row_widgets = {}
                self.queue_row_widgets[job_key] = {
                    'frame': entry_frame,
                    'status': job.status,
                    'tooltip_text': job_tooltip,
                    'tooltips': [tt_frame],
                    'cancel_btn': cancel_btn,
                    'cancel_tt': cancel_tt,
                    'repeat_btn': repeat_btn,
                    'repeat_tt': repeat_tt,
                    'partial_btn': partial_btn,
                    'partial_tt': partial_tt,
                    'edit_btn': edit_btn,
                    'edit_tt': edit_tt
                }

        # Remove rows no longer present
        if hasattr(self, 'queue_row_widgets'):
            to_remove = [key for key in list(self.queue_row_widgets.keys()) if key not in current_keys]
            for key in to_remove:
                row = self.queue_row_widgets.pop(key)
                if row['frame'].winfo_exists():
                    row['frame'].destroy()
                    
        # Update queue tab title
        new_name = f'{t("tab_queue")} ({len(self.queue.jobs) - len(self.queue.get_waiting_jobs()) - len(self.queue.get_running_jobs())}/{len(self.queue.jobs)})'
        old_name = self.tabview._name_list[1]
        if new_name != old_name:
            self.tabview.rename(old_name, new_name)
            if self.tabview.get() == old_name:
                self.tabview.set(new_name)
        # Update controls state
        try:
            self.update_queue_controls()
        except Exception:
            pass

    def update_queue_controls(self):
        """Enable/disable and label the queue control buttons based on state."""
        if getattr(self, '_headless', False):
            return
        try:
            has_running = len(self.queue.get_running_jobs()) > 0
            has_pending = self.queue.has_pending_jobs()

            # Run button: enabled only if there are pending jobs and nothing is running
            self.queue_run_btn.configure(text=t('queue_run_button'))
            if (not has_running) and has_pending:
                self.queue_run_btn.configure(state=ctk.NORMAL)
            else:
                self.queue_run_btn.configure(state=ctk.DISABLED)

            # Stop button: enabled if something is running or pending
            if has_running or has_pending:
                self.queue_stop_btn.configure(state=ctk.NORMAL)
            else:
                self.queue_stop_btn.configure(state=ctk.DISABLED)

            # Clear button: enabled if any job could be removed (all but running)
            if self.queue.has_inactive_jobs():
                self.queue_clear_btn.configure(state=ctk.NORMAL)
            else:
                self.queue_clear_btn.configure(state=ctk.DISABLED)
        except Exception:
            pass

    def on_queue_run(self):
        """Start processing pending jobs if idle."""
        try:
            has_running = len(self.queue.get_running_jobs()) > 0
            has_pending = self.queue.has_pending_jobs()
            if (not has_running) and has_pending:
                wkr = Thread(target=self.transcription_worker, args=(), daemon=True)
                self._worker_threads.append(wkr)
                wkr.start()
            self.update_queue_controls()
        except Exception:
            pass

    def on_queue_stop(self, ask_before_canceling=True) -> bool:
        """Ask for confirmation, then cancel running job and mark all pending jobs as canceled.
        Returns False if user does not confirm cancelation."""
        try:
            if (ask_before_canceling and
                   (self.queue.is_running() or self.queue.has_pending_jobs()) and 
                   not tk.messagebox.askyesno(title='noScribe', message=t('queue_cancel_all_confirm'))):
                return False
            # Mark waiting jobs as canceled immediately
            for job in self.queue.get_waiting_jobs():
                try:
                    job.set_canceled(t('err_user_cancelation'))
                except Exception:
                    job.set_canceled('Canceled by user')
            # If something is running, reflect canceling state and signal cancel
            for job in self.queue.get_running_jobs():
                if job.status != JobStatus.CANCELING:
                    job.status = JobStatus.CANCELING
            self.cancel = True
            self._cancel_job_only = False
            self.update_queue_table()
        except Exception:
            pass
        return True

    def on_queue_clear(self):
        """Remove all jobs from the queue list except running ones,
        after confirmation. A running job keeps processing."""
        try:
            # The button is disabled when there is nothing to clear, but the
            # last waiting job can start running between redraw and click.
            if not self.queue.has_inactive_jobs():
                return
            if not tk.messagebox.askyesno(title='noScribe',
                                          message=t('queue_clear_confirm')):
                return
            self.queue.clear_inactive()
            self.update_queue_table()
        except Exception as e:
            self.logn(f'Queue action error: {e}', 'error')

    def _on_queue_row_action(self, job: TranscriptionJob):
        """Handle click on the small X button for a job row."""
        try:
            if job.status == JobStatus.WAITING:
                # Confirm deletion of waiting job
                if tk.messagebox.askyesno(title='noScribe', message=t('queue_remove_waiting')):
                    try:
                        self.queue.jobs.remove(job)
                    except ValueError:
                        pass
                    self.update_queue_table()
            elif job.status in [JobStatus.AUDIO_CONVERSION, JobStatus.WAITING_FOR_SERVER, JobStatus.SPEAKER_IDENTIFICATION, JobStatus.TRANSCRIPTION]:
                # Confirm cancel of running job
                if tk.messagebox.askyesno(title='noScribe', message=t('transcription_canceled')):
                    self.logn()
                    self.logn(t('start_canceling'))
                    self.update()
                    # reflect canceling state in queue immediately
                    try:
                        job.status = JobStatus.CANCELING
                        self.update_queue_table()
                    except Exception:
                        pass
                    # Only cancel the current job, not the entire queue
                    self._cancel_job_only = True
                    self.cancel = True
                    self.inference_backend.cancel()
            else:
                # Finished, canceling or error -> remove from list after confirmation
                if tk.messagebox.askyesno(title='noScribe', message=t('queue_remove_entry')):
                    try:
                        self.queue.jobs.remove(job)
                    except ValueError:
                        pass
                    self.update_queue_table()
        except Exception as e:
            # Log any UI handling error silently
            self.logn(f'Queue action error: {e}', 'error')

    def _on_queue_row_repeat(self, job: TranscriptionJob):
        """Repeat a job: set to WAITING if others are running, else start immediately."""
        try:
            if job.status not in [JobStatus.ERROR, JobStatus.CANCELED]:
                return
            # Confirm override if output file conflicts with other jobs (ignore this job itself)
            if not confirm_output_override(self.queue, job.transcript_file, ignore_job=job):
                return
            # reset job timing and messages
            job.error_message = None
            job.error_tb = None
            job.started_at = None
            job.finished_at = None
            job.status = JobStatus.WAITING
            self.update_queue_table()

            has_running = len(self.queue.get_running_jobs()) > 0
            if has_running:
                return

            # no running jobs: start this one immediately
            try:
                start_idx = self.queue.jobs.index(job)
            except ValueError:
                start_idx = None
            if start_idx is not None:
                wkr = Thread(target=self.transcription_worker, kwargs={"start_job_index": start_idx}, daemon=True)
                self._worker_threads.append(wkr)
                wkr.start()
        except Exception as e:
            self.logn(f'Queue repeat error: {e}', 'error')
    
    def _on_queue_row_edit(self, job: TranscriptionJob):
        self.openLink(f'file://{job.transcript_file}')

    def _on_queue_row_open_partial(self, job: TranscriptionJob):
        """Open the partial transcript file (HTML in editor, TXT/VTT via default app)."""
        try:
            path = getattr(job, 'transcript_file', '') or ''
            if not path or not os.path.exists(path):
                try:
                    self.logn(t('err_partial_not_found'), 'error')
                except Exception:
                    pass
                try:
                    tk.messagebox.showerror(title='noScribe', message=t('err_partial_not_found'))
                except Exception:
                    pass
                return
            try:
                self.logn(t('log_open_partial', file=path))
            except Exception:
                pass
            self.openLink(f'file://{path}')
        except Exception:
            pass

    def launch_editor(self, file=''):
        # Launch the editor in a separate process so that in can stay running even if noScribe quits.
        # Source: https://stackoverflow.com/questions/13243807/popen-waiting-for-child-process-even-when-the-immediate-child-has-terminated/13256908#13256908 
        # set system/version dependent "start_new_session" analogs
  
        if not getattr(self, '_headless', False) and get_ident() != self._ui_thread_id:
            self._dispatch_ui(lambda: self.launch_editor(file))
            return

        if file == '':
            # get last finished job (if any)
            jobs = self.queue.get_finished_jobs()
            if len(jobs) > 0:
                file = jobs[-1].transcript_file
            
        if file == '':
            # no file or finished job to open
            if not tk.messagebox.askyesno(title='noScribe', message=t('err_editor_no_file')):
                return

        ext = os.path.splitext(file)[1][1:]
        if file != '' and ext != 'html':
            # wrong format
            file = ''
            if not tk.messagebox.askyesno(title='noScribe', message=t('err_editor_invalid_format')):
                return

        program: str = None
        if platform.system() == 'Windows':
            program = impres.files("noScribeEdit") / "noScribeEdit.exe"
        elif platform.system() == "Darwin": # = MAC
            # The frozen app uses the separately installed editor. Do not try
            # importlib.resources there: noScribeEdit is intentionally not
            # part of the noScribe bundle and therefore is not importable.
            if getattr(sys, "frozen", False):
                program = Path("/Applications") / "noScribeEdit.app" / "Contents" / "MacOS" / "noScribeEdit"
            else:
                program = impres.files("noScribeEdit") / "noScribeEdit"
        elif platform.system() == "Linux":
            if hasattr(sys, "_MEIPASS"):
                program = Path(sys._MEIPASS) / "noScribeEdit" / "noScribeEdit"
            else:
                program = impres.files("noScribeEdit") / "noScribeEdit.py"
        kwargs = {}
        if platform.system() == 'Windows':
            # from msdn [1]
            CREATE_NEW_PROCESS_GROUP = 0x00000200  # note: could get it from subprocess
            DETACHED_PROCESS = 0x00000008          # 0x8 | 0x200 == 0x208
            kwargs.update(creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP)  
        else:  # should work on all POSIX systems, Linux and macOS 
            kwargs.update(start_new_session=True)

        if program is not None and os.path.exists(program):
            popenargs = [program]
            if platform.system() == "Linux" and not hasattr(sys, "_MEIPASS"): # only do this, if you run as python script; Linux python vs. executable needs refinement
                popenargs = [sys.executable, program]
            if file != '':
                popenargs.append(file)
            if platform.system() == "Linux" and hasattr(sys, "_MEIPASS"):
                env = os.environ.copy()
                original = env.get("LD_LIBRARY_PATH_ORIG")
                if original is None:
                    env.pop("LD_LIBRARY_PATH", None)
                else:
                    env["LD_LIBRARY_PATH"] = original
                kwargs["env"] = env
            Popen(popenargs, **kwargs)
        else:
            self.logn(t('err_noScribeEdit_not_found'), 'error')

    def openLink(self, link: str) -> None:
        if link.startswith('file://') and link.endswith('.html'):
            self.launch_editor(link[7:])
        else: 
            webbrowser.open(link)
    
    def log(self, txt: str = '', tags: list = [], where: str = 'both', link: str = '', tb: str = '') -> None:
        """ Log to main window (where can be 'screen', 'file', or 'both') 
        tb = formatted traceback of the error, only logged to file
        """
        
        # Handle screen logging if requested and textbox exists
        if where != 'file': 
            if txt[:-1] != t('welcome_instructions'):
                print(txt, end='')            
            if not getattr(self, '_headless', False):
                # partial binds the text now: the file part below rewrites txt,
                # and from a worker thread this runs later, on the UI thread.
                self._dispatch_ui(
                    partial(self._append_log_text, txt, tags, link, tb, where)
                )

        # Handle file logging if requested
        if where != 'screen' and self.log_file and not self.log_file.closed:
            try:
                if tags == 'error':
                    txt = f'ERROR: {txt}'
                if tb != '':
                    txt = f'{txt}\nTraceback:\n{tb}' 
                self.log_file.write(txt)
                self.log_file.flush()
            except Exception as e:
                # If we get here, both screen and file logging failed
                # As a last resort, print to stderr to not lose the error
                import sys
                print(f"Critical error - both screen and file logging failed: {str(e)}\nOriginal error: {txt}\nOriginal traceback:\n{tb}", file=sys.stderr)

    def _append_log_text(self, txt, tags, link, tb, where):
        if not hasattr(self, 'log_textbox') or not self.log_textbox.winfo_exists():
            return
        try:
            self.log_textbox.configure(state=tk.NORMAL)
            # Limit the live log to keep long transcriptions responsive.
            if self.log_len > 5000:
                self.log_textbox.delete("1.0", f"1.0 + {self.log_len - 3000} chars")
                self.log_len = 3000
            if link:
                # A single tag comes as a string ('error'), several as a list.
                tags = ([tags] if isinstance(tags, str) else tags) + self.hyperlink.add(partial(self.openLink, link))
            self.log_textbox.insert(tk.END, txt, tags)
            self.log_textbox.yview_moveto(1)
            self.log_len += len(txt)
            self.log_textbox.configure(state=tk.DISABLED)
        except Exception as e:
            if where == 'both':
                self.log(
                    f"Error updating log_textbox: {str(e)}\nOriginal error: {txt}",
                    tags='error', where='file', tb=tb
                )

    def _replace_log_text(self, txt, tags, link, tb, where):
        """Replace the current screen-log line as one atomic UI operation."""
        if not hasattr(self, 'log_textbox') or not self.log_textbox.winfo_exists():
            return
        try:
            self.log_textbox.configure(state=tk.NORMAL)
            previous = self.log_textbox.get("end-1c linestart", "end-1c")
            self.log_textbox.delete("end-1c linestart", "end-1c")
            self.log_len = max(0, self.log_len - len(previous))
            self.log_textbox.configure(state=tk.DISABLED)
            self._append_log_text(txt, tags, link, tb, where)
        except Exception as error:
            if where == 'both':
                self.log(
                    f"Error replacing log_textbox line: {error}\nOriginal error: {txt}",
                    tags='error', where='file', tb=tb
                )

    def logn(self, txt: str = '', tags: list = [], where: str = 'both', link:str = '', tb: str = '') -> None:
        """ Log with a newline appended """
        self.log(f'{txt}\n', tags, where, link, tb)

    def logr(self, txt: str = '', tags: list = [], where: str = 'both', link:str = '', tb: str = '') -> None:
        """ Replace the last line of the log """
        if where != 'file':
            print(f'\r{txt}', end='')
            if not getattr(self, '_headless', False):
                self._dispatch_ui(
                    lambda: self._replace_log_text(txt, tags, link, tb, where)
                )
        if where != 'screen':
            self.log(txt, tags, 'file', link, tb)

    def create_default_transcript_names(self, dir=None):
        self.transcript_files_list = []
        if 'default_filetype' not in config:
            config['default_filetype'] = 'html'

        # Collect audio file names.
        for f in self.audio_files_list:
            f = Path(f)
            if dir:
                self.transcript_files_list.append(Path(dir) / f'{f.stem}.{config["default_filetype"]}')
            else:
                self.transcript_files_list.append(f'{f.with_name(f.stem)}.{config["default_filetype"]}')

        # Ensure to not override anything and that we have unique file names.
        # Make sure here that every file is a `Path`.
        self.transcript_files_list = utils.create_unique_filenames([Path(x) for x in self.transcript_files_list])

        if len(self.transcript_files_list) > 1:
            self.button_transcript_file_name.configure(text=t('multiple_audio_files'))
        elif len(self.transcript_files_list) == 1:
            self.button_transcript_file_name.configure(text=self.transcript_files_list[0].name)
        else:
            self.button_transcript_file_name.configure(text='')

        self.logn()
        log_msg = t('log_transcript_filename')
        for fn in self.transcript_files_list:
            log_msg += f'\n{fn}'
        self.logn(log_msg)

    def set_output_filetype(self, file_ext):
        """Remember the transcript format. `default_filetype` is used to generate
        transcript names, `last_filetype` preselects the save dialog; they must
        stay in sync. Returns False for unsupported extensions."""
        file_ext = (file_ext or '').lstrip('.').lower()
        if file_ext not in OUTPUT_FILETYPES:
            return False
        config['default_filetype'] = file_ext
        config['last_filetype'] = file_ext
        return True

    def ask_output_format(self):
        """Ask which format the transcripts of a batch should have.

        For a single file the format is part of the save dialog, but a batch
        only gets a folder picker, so the format would silently stay at the
        previous value. This small dialog fills that gap. Returns the chosen
        extension, or None if the user cancelled.
        """
        if getattr(self, '_headless', False):
            return None
        current = config.get('last_filetype', 'html')
        if current not in OUTPUT_FILETYPES:
            current = 'html'

        dlg = ctk.CTkToplevel(self)
        dlg.title('noScribe')
        dlg.resizable(False, False)
        dlg.transient(self)
        chosen = {}

        # Same names as the file type list of the save dialog, e.g.
        # "WebVTT Subtitles (also for EXMARaLDA) (.vtt)".
        labels = {f'{desc} (.{ext})': ext for ext, desc in OUTPUT_FILETYPES.items()}
        current_label = next(lbl for lbl, ext in labels.items() if ext == current)

        ctk.CTkLabel(dlg, text=t('output_format_selection'), wraplength=400,
                     justify='left').pack(padx=20, pady=(20, 15), anchor='w')
        fmt_var = ctk.StringVar(value=current_label)
        ctk.CTkOptionMenu(dlg, width=400, variable=fmt_var, anchor='w',
                          values=list(labels)).pack(padx=20, pady=(0, 20), anchor='w')

        def _confirm(event=None):
            chosen['file_ext'] = labels.get(fmt_var.get())
            dlg.destroy()

        ctk.CTkButton(dlg, width=100, text='OK', command=_confirm).pack(padx=20, pady=(0, 20))
        dlg.bind('<Return>', _confirm)
        dlg.bind('<Escape>', lambda e: dlg.destroy())

        # center over the main window
        dlg.update_idletasks()
        x = self.winfo_rootx() + max((self.winfo_width() - dlg.winfo_width()) // 2, 0)
        y = self.winfo_rooty() + max((self.winfo_height() - dlg.winfo_height()) // 3, 0)
        dlg.geometry(f'+{x}+{y}')
        dlg.grab_set()
        dlg.focus()
        self.wait_window(dlg)
        return chosen.get('file_ext')

    def button_audio_file_event(self):
        windowing_system = self.tk.call('tk', 'windowingsystem')
        if windowing_system == 'win32':
            # The Windows dialog takes the quoted list, unchanged.
            initialfile = " ".join(f'"{os.path.basename(path)}"' for path in self.audio_files_list)
        elif (windowing_system == 'aqua' and len(self.audio_files_list) == 1
              and os.path.isfile(self.audio_files_list[0])):
            # The macOS panel has no name field and opens at initialdir plus
            # initialfile, which Tk joins as a URL: one percent-encoded name
            # selects that file. Anything naming no file (a quoted list, a raw
            # "#" or "?", a file since moved) sent the panel to the last-used
            # folder, and selecting only the first file of a batch would
            # shrink the batch on a plain Open.
            initialfile = urllib.parse.quote(os.fsencode(os.path.basename(self.audio_files_list[0])))
        else:
            # Tk's own dialog (X11: Linux, BSD) appends every confirmed file to
            # the initial selection, so a file once picked could never be
            # deselected and the list grew with each reopening (#340). Fixed in
            # Tk by ticket 56eec524d7 (check-ins 995f3494 on trunk, c95ac18f on 8.6).
            initialfile = ''
        fn = tk.filedialog.askopenfilename(initialdir=os.path.dirname(self.audio_files_list[0] if len(self.audio_files_list) > 0 else ''), 
                                           initialfile=initialfile,
                                           multiple=True)
        if fn and len(fn) > 0:
            if tuple(fn) != tuple(self.audio_files_list):
                self.entry_speaker_names.delete(0, 'end')
            self.audio_files_list = fn
            msg = t('log_audio_file_selected')
            for f in fn:
                msg += f'\n{f}'
            self.logn()
            self.logn(msg)
            if len(fn) == 1:
                self.button_audio_file_name.configure(text=os.path.basename(self.audio_files_list[0]))
            else:
                self.button_audio_file_name.configure(text=t('multiple_audio_files'))
                # A batch never opens the save dialog (which carries the format
                # list), so ask once for the format of all transcripts here.
                # Cancelling keeps the format of the previous run.
                self.set_output_filetype(self.ask_output_format())
            self.create_default_transcript_names()

    def button_transcript_file_event(self):
        if len(self.audio_files_list) == 0:
            # select audio first
            tk.messagebox.showerror(title='noScribe', message=t('err_no_audio_file'))
            return                    
        if len(self.transcript_files_list) > 0:
            _initialdir = os.path.dirname(self.transcript_files_list[0])
            _initialfile = os.path.basename(self.transcript_files_list[0])
        else:
            _initialdir = ''
            _initialfile = ''            
        if not ('last_filetype' in config):
            config['last_filetype'] = 'html'
        filetypes = [(desc, f'*.{ext}') for ext, desc in OUTPUT_FILETYPES.items()]
        for i, ft in enumerate(filetypes):
            if ft[1] == f'*.{config["last_filetype"]}':
                filetypes.insert(0, filetypes.pop(i))
                break
        
        if len(self.audio_files_list) > 1:
            # Multiple audio files: only the output directory is chosen here.
            # The format was already asked when the batch was selected, so it
            # is kept; picking the audio files again is the way to change it.
            # The hint that a folder is asked for and the names are generated
            # goes into the folder panel itself on macOS, where Tk's `-message`
            # exists, so the modal box before it would only repeat it. The other
            # platforms have no such option and keep the modal box.
            dir_opts = {'title': 'noScribe', 'initialdir': _initialdir}
            if sys.platform == 'darwin':
                dir_opts['message'] = t('output_dir_selection')
            else:
                tk.messagebox.showinfo(title='noScribe', message=t('output_dir_selection'))
            dir = tk.filedialog.askdirectory(**dir_opts)
            if not dir:
                return
            # logs the generated names itself
            self.create_default_transcript_names(dir)
        else:
            # single audio file, select an output file name
            fn = tk.filedialog.asksaveasfilename(initialdir=_initialdir, initialfile=_initialfile, 
                                                filetypes=filetypes, 
                                                defaultextension=config['last_filetype'])
            if not fn:
                return
            file_ext = os.path.splitext(fn)[1][1:].lower()
            if not self.set_output_filetype(file_ext):
                tk.messagebox.showerror(title='noScribe', message=t('err_unsupported_output_format', file_type=file_ext))
                return
            self.transcript_files_list = [fn]
            self.button_transcript_file_name.configure(text=os.path.basename(fn))
            self.logn()
            self.logn(t('log_transcript_filename') + f'\n{fn}')
        
    def set_progress(self, step, value, speaker_detection='none'):
        """ Update state of the progress bar """
        if getattr(self, '_headless', False):
            return
        if get_ident() != self._ui_thread_id:
            self._dispatch_ui(lambda: self.set_progress(step, value, speaker_detection))
            return
        progr = -1
        if step == 1:
            progr = value * 0.05 / 100
        elif step == 2:
            progr = 0.05 # (step 1)
            progr = progr + (value * 0.45 / 100)
        elif step == 3:
            if speaker_detection != 'none':
                progr = 0.05 + 0.45 # (step 1 + step 2)
                progr_factor = 0.5
            else:
                progr = 0.05 # (step 1)
                progr_factor = 0.95
            progr = progr + (value * progr_factor / 100)
        if progr >= 1:
            progr = 0.99 # whisper sometimes still needs some time to finish even if the progress is already at 100%. This can be confusing, so we never go above 99%...

        if abs(progr - self.current_progress) < 0.01:
            # stop updating progress bars if the change is less than 1% (0.01)
            return
        self.current_progress = progr
        
        # Update log_progress_bar
        if self.current_progress > 0:
            self.log_progress_bar.set(self.current_progress)
            if not self.log_progress_bar.winfo_ismapped():
                self.log_progress_bar.pack(padx=(0,10), pady=0, expand=True, fill='x', anchor='sw', side='left')
                self.log_stop_btn.configure(state=ctk.NORMAL)
        else:
            self.log_progress_bar.set(0)
            if self.log_progress_bar.winfo_ismapped():
                self.log_progress_bar.pack_forget()
                self.log_stop_btn.configure(state=ctk.DISABLED)
        
        # Update progress of currently running job in queue table
        if progr >= 0:
            running_jobs = self.queue.get_running_jobs()
            if running_jobs:
                current_job = running_jobs[0]  # Get the first running job
                current_job.progress = progr
                
                # Update the progress bar background for this job
                job_key = id(current_job)
                if hasattr(self, 'queue_row_widgets') and job_key in self.queue_row_widgets:
                    row = self.queue_row_widgets[job_key]
                    if hasattr(row['frame'], 'set_progress'):
                        row['frame'].set_progress(progr)

    def _on_speaker_detection_changed(self, value=None):
        """Show the speaker-names field only when speaker detection is active.
        With detection off ('none') there are no speakers to map names to."""
        if self.option_menu_speaker.get() == 'none':
            self.label_speaker_names.grid_remove()
            self.entry_speaker_names.grid_remove()
        else:
            self.label_speaker_names.grid()
            self.entry_speaker_names.grid()

    def save_ui_state(self):
        """Remember the current option settings for the next run."""
        config['last_language'] = self.option_menu_language.get()
        config['last_speaker'] = self.option_menu_speaker.get()
        # Names belong to the selected recording, not to future sessions.
        config.pop('last_speaker_names', None)
        selected_model = self.transcription_model_options.get(
            self.option_menu_whisper_model.get()
        )
        if selected_model is not None:
            config['last_whisper_model'] = str(selected_model.ref)
        config['last_pause'] = self.option_menu_pause.get()
        config['last_overlapping'] = self.check_box_overlapping.get()
        config['last_timestamps'] = self.check_box_timestamps.get()
        config['last_disfluencies'] = self.check_box_disfluencies.get()
        save_config()

    def collect_transcription_options(self) -> TranscriptionQueue:
        """Collect all transcription options from UI and config and creates a
        TranscriptionQueue for each audio file"""
        # Validate required inputs
        if len(self.audio_files_list) == 0:
            raise ValueError(t('err_no_audio_file'))
        
        if len(self.transcript_files_list) == 0:
            raise ValueError(t('err_no_transcript_file'))
        
        # Parse time range from UI
        start_time = None
        val = self.entry_start.get()
        if val != '':
            start_time = utils.str_to_ms(val)
        
        stop_time = None
        val = self.entry_stop.get()
        if val != '':
            stop_time = utils.str_to_ms(val)
        
        # Get whisper model path
        sel_whisper_model = self.option_menu_whisper_model.get()
        if sel_whisper_model not in self.transcription_model_options:
            raise FileNotFoundError(f"The whisper model '{sel_whisper_model}' does not exist.")
        transcription_model = self.transcription_model_options[sel_whisper_model].ref
        # Persist the options the moment they are actually used. Saving only in
        # on_closing loses the last change
        # whenever the shutdown path bails early or is bypassed (Cmd+Q).
        self.save_ui_state()

        queue = TranscriptionQueue()
        if len(self.audio_files_list) != len(self.transcript_files_list):
            self.create_default_transcript_names()

        for i in range(len(self.audio_files_list)):
            job = create_transcription_job(
                audio_file=self.audio_files_list[i],
                transcript_file=self.transcript_files_list[i],
                start_time=start_time,
                stop_time=stop_time,
                language_name=self.option_menu_language.get(),
                transcription_model=transcription_model,
                diarization_model=select_diarization_model(
                    self.inference_backend, transcription_model,
                    _num_speakers(self.option_menu_speaker.get()),
                ),
                speaker_detection=self.option_menu_speaker.get(),
                speaker_names=self.entry_speaker_names.get(),
                overlapping=self.check_box_overlapping.get(),
                timestamps=self.check_box_timestamps.get(),
                disfluencies=self.check_box_disfluencies.get(),
                pause=self.option_menu_pause.get(),  # Pass string value
                cli_mode=False
            )
            # Handle VTT format warnings in GUI mode
            if job.output_format == 'vtt' and (job.pause > 0 or job.overlapping or job.timestamps):
                self.logn()
                self.logn(t('err_vtt_invalid_options'), 'error')
            
            queue.add_job(job)
        
        return queue

    def _apply_speaker_name(self, speaker, job, warn=True):
        """Map a diarization speaker label (e.g. "S01" or "//S01") to the name
        it is written under: a user-provided name, or a number. Both are assigned
        in the order speakers first appear in the transcript, so the first person
        heard gets the first name, or S00 -- pyannote's own labels are cluster
        numbers, under which whoever opens the recording may just as well be S01.

        The numbering happens here, where a speaker is first *written*, and not on
        the diarization: across 132 test recordings the first diarization turn
        belonged to someone other than the speaker of the first transcript segment
        in 17 (two turns starting in the same millisecond, a noise before the
        first sentence, a long first segment), and those transcripts would still
        have opened with S01.
        """
        names = job.speaker_names or []
        if not speaker:
            return speaker
        overlapping = speaker.startswith('//')
        base = speaker[2:] if overlapping else speaker
        if not base:
            return speaker
        mapping = job.speaker_name_map
        if base not in mapping:
            idx = len(mapping)
            if idx < len(names):
                mapping[base] = names[idx]
            else:
                # No name for this speaker: number it by its place in the order
                # of appearance, like everyone else -- stepping over a number
                # that somebody was given as a name.
                taken = set(names) | set(mapping.values())
                mapping[base] = next(f'S{n:02d}' for n in range(idx, idx + len(taken) + 1)
                                     if f'S{n:02d}' not in taken)
                # More speakers than names. This can't be caught up front with
                # "auto" (the count is only known now), so note it in the log —
                # non-modal, so it never interrupts an unattended run. idx grows
                # by one per new speaker, so this is the first overflow.
                if names and idx == len(names) and warn:
                    self.logn()
                    self.logn(t('warn_speaker_names_more_speakers', n_names=len(names)), 'error')
        name = mapping[base]
        return f'//{name}' if overlapping else name

    @staticmethod
    def _speaker_key(job):
        """Which of pyannote's labels each written speaker stands for, for the log
        file: its diarization turns carry pyannote's labels, and a transcript "S01"
        looks like "SPEAKER_01" without being it."""
        return ', '.join(f'{name} = SPEAKER_{label[1:]}' for label, name in job.speaker_name_map.items())

    def transcription_worker(self, start_job_index=None):
        """Process transcription jobs from the queue"""
        queue_start_time = datetime.datetime.now()
        queue_jobs_processed = 0
        job = None
        stopped_by_user = False  # Stop pressed while the job ran, which still finished
        self.cancel = False

        try:
            # Log queue summary
            summary = self.queue.get_queue_summary()
            self.logn()
            self.logn(t('queue_start'), 'highlight')
            pending = len(self.queue.get_waiting_jobs())
            if pending > 0:
                self.logn(t('queue_start_jobs', total=pending))
            else:
                self.logn(t('queue_none_waiting'))                
            # Process each job in the queue
            while self.queue.has_pending_jobs():
                # If global cancel was requested (via Stop button), cancel all waiting jobs
                if self.cancel and not self._cancel_job_only:
                    for job in self.queue.get_waiting_jobs():
                        job.set_canceled(t('err_user_cancelation'))
                        self.update_queue_table()
                    break
                
                # Get next job
                job = None
                if start_job_index and start_job_index < len(self.queue.jobs):
                    job = self.queue.jobs[start_job_index]
                    if job.status != JobStatus.WAITING:
                        job = None
                if job is None:
                    job = self.queue.get_next_waiting_job()
                if not job:
                    break
                
                # Process the job
                try:
                    self.logn()
                    self.logn(t('start_job', audio_file=os.path.basename(job.audio_file)), 'highlight')
  
                    # Process single job
                    self._process_single_job(job)
                    
                    queue_jobs_processed += 1
                    # Both Stop buttons mark the running job CANCELING; a job
                    # that finishes anyway (Stop during the voice check, whose
                    # transcript is complete) is FINISHED from here on.
                    stopped_by_user = job.status == JobStatus.CANCELING
                    job.set_finished()
                    self.update_queue_table()
                    
                except Exception as e:
                    # Distinguish cancellation from real errors
                    error_msg = _gui_error_message(e, job.error_message)
                    if str(e) == t('err_user_cancelation') or self.cancel:
                        # A user cancel is not an error: log the plain message,
                        # not a traceback that makes it look like a crash.
                        job.set_canceled(t('err_user_cancelation'))
                        self.update_queue_table()
                        self.logn(t('err_user_cancelation'), 'error')
                    else:
                        job.set_error(error_msg)
                        self.update_queue_table()
                        self.logn(error_msg, 'error')
                        traceback_str = job.error_tb or traceback.format_exc()
                        self.logn(f"Job error details: {traceback_str}", where='file')
                        print(f"Job error details: {traceback_str}")
                finally:
                    # If we were canceling only the current job, reset flags after it stops
                    if self._cancel_job_only:
                        self.cancel = False
                        self._cancel_job_only = False
            
            # Log final summary
            final_summary = self.queue.get_queue_summary()
            self.logn()
            self.logn(t('queue_complete'), 'highlight')
            self.logn(t('total_jobs', total=final_summary['total']))
            self.logn(t('completed', finished=final_summary['finished']))
            self.logn(t('failed', errors=final_summary['errors']))
            self.logn(t('canceled_summary', canceled=final_summary['canceled']))
            
            # Log total processing time
            total_time = datetime.datetime.now() - queue_start_time
            total_seconds = "{:02d}".format(int(total_time.total_seconds() % 60))
            total_time_str = f'{int(total_time.total_seconds() // 60)}:{total_seconds}'
            self.logn(t('processing_time', total_time_str=total_time_str))
            
            # open editor if only a single file was processed
            if not getattr(self, '_headless', False) \
                    and queue_jobs_processed == 1 \
                    and job \
                    and job.output_format == 'html' \
                    and job.status == JobStatus.FINISHED \
                    and not stopped_by_user \
                    and get_config_flag('auto_edit_transcript', True):
                # (Whoever pressed Stop wants no editor, even for a transcript
                # that was complete when the voice check was stopped.)
                self.launch_editor(job.transcript_file)
            elif queue_jobs_processed > 1 and not getattr(self, '_headless', False):
                # if more than one job has been processed, switch to queue tab for an overview 
                self._dispatch_ui(lambda: self.tabview.set(self.tabview._name_list[1]))
            
        except Exception as e:
            self.logn(f"Queue processing error: {str(e)}", 'error')
            traceback_str = traceback.format_exc()
            self.logn(f"Queue error details: {traceback_str}", where='file')
        
        finally:
            # Hide progress
            self.set_progress(0, 0)
            try:
                self.update_queue_controls()
            except Exception:
                pass

    def _process_single_job(self, job: TranscriptionJob):
        """Process a single transcription job"""
        proc_start_time = datetime.datetime.now()
        job.set_running()
        self.update_queue_table()
        
        tmpdir = TemporaryDirectory('noScribe')
        remote_audio = model_uses_remote_backend(
            self.inference_backend, job.transcription_model
        ) or (
            job.diarization_enabled
            and model_uses_remote_backend(
                self.inference_backend, job.diarization_model
            )
        )
        tmp_audio_file = os.path.join(tmpdir.name, 'tmp_audio.wav')
        tmp_remote_audio_file = (
            os.path.join(tmpdir.name, 'tmp_audio.flac') if remote_audio else None
        )
        orig_transcript_file = job.transcript_file
        speaker_setting = _job_speaker_setting(job)
        timestamp_interval = int(get_config('timestamp_interval', 60_000))
        timestamp_color = str(get_config('timestamp_color', '#78909C'))
        pause_marker = str(get_config('pause_seconds_marker', '.'))
        auto_save = job.auto_save

        try:
            model_name = transcription_model_name(
                self.transcription_model_labels, job.transcription_model
            )
            # The engine behind the speakers, for the header and the log
            # ("loading_nemotron").
            diarization_engine = self._model_engine(job.diarization_model, 'pyannote')
            option_info = format_transcript_options(
                job, model_name, self._model_display_name(job.diarization_model))

            # Create log file
            if not os.path.exists(f'{config_dir}/log'):
                os.makedirs(f'{config_dir}/log')
            self.log_file = open(f'{config_dir}/log/{Path(job.transcript_file).stem}.log', 'w', encoding="utf-8")

            # Log backend-independent job configuration.
            self.logn(f'transcription model: {job.transcription_model}', where='file')

            # Log CPU capabilities
            self.logn("=== CPU FEATURES ===", where="file")
            if platform.system() == 'Windows':
                self.logn("System: Windows", where="file")
                for key, value in cpufeature.CPUFeature.items():
                    self.logn('    {:24}: {}'.format(key, value), where="file")
            elif platform.system() == "Darwin": # = MAC
                self.logn(f"System: MAC {platform.machine()}", where="file")
            try:

                #-------------------------------------------------------
                # 1) Convert Audio

                self.logn()
                self.logn(t('start_audio_conversion'), 'highlight')

                try:
                    # Add audio conversion job.
                    self._ffmpeg_proc = audio.convert.ToWav(
                        Path(job.audio_file),
                        Path(tmp_audio_file),
                        force=True
                    )
                    self._ffmpeg_proc.open()

                    if job.start > 0:
                        self._ffmpeg_proc.seek(job.start)

                    if job.stop > 0:
                        self._ffmpeg_proc.stop_after(job.stop)

                    # Poll loop to allow responsive cancel during conversion
                    while self._ffmpeg_proc.convert():
                        if self.cancel:
                            # TODO: replace this with an UserCancelException or
                            # similar.
                            raise Exception(t('err_user_cancelation'))

                    # Conversion can begin before the requested start by part
                    # of a frame, or later if a video's audio track is delayed.
                    # Use its actual media position for all exported timestamps.
                    transcript_start = self._ffmpeg_proc.start_offset_ms

                except Exception as e:
                    traceback_str = traceback.format_exc()

                    # Distinguish cancel vs. real error during audio conversion
                    if str(e) == t('err_user_cancelation') or self.cancel:
                        job.set_canceled(t('err_user_cancelation'))
                        self.update_queue_table()
                        raise e
                    else:
                        job.set_error(f"{t('err_converting_audio')}: {e}", traceback_str)
                        self.update_queue_table()
                        raise Exception(t('err_ffmpeg'), job.error_message) from e

                finally:
                    decode_error_count = getattr(self._ffmpeg_proc, "decode_error_count", 0)
                    if self._ffmpeg_proc is not None:
                        self._ffmpeg_proc.close()
                        self._ffmpeg_proc = None

                if decode_error_count > 0:
                    self.logn(
                        t(
                            'audio_conversion_skipped_invalid_packets',
                            count=decode_error_count,
                        )
                    )

                if tmp_remote_audio_file:
                    try:
                        self._ffmpeg_proc = audio.convert.ToFlac(
                            Path(tmp_audio_file),
                            Path(tmp_remote_audio_file),
                            force=True,
                        )
                        self._ffmpeg_proc.open()
                        while self._ffmpeg_proc.convert():
                            if self.cancel:
                                raise Exception(t('err_user_cancelation'))
                    except Exception as e:
                        traceback_str = traceback.format_exc()
                        if str(e) == t('err_user_cancelation') or self.cancel:
                            job.set_canceled(t('err_user_cancelation'))
                            self.update_queue_table()
                            raise
                        job.set_error(
                            f"{t('err_converting_audio')}: {e}", traceback_str
                        )
                        self.update_queue_table()
                        raise Exception(t('err_ffmpeg'), job.error_message) from e
                    finally:
                        if self._ffmpeg_proc is not None:
                            self._ffmpeg_proc.close()
                            self._ffmpeg_proc = None
                self.logn(t('audio_conversion_finished'))
                self.set_progress(1, 100, speaker_setting)
                remote_workflow_result = None
                diarization = []
                diarization_result = None
                remote_workflow_pending = (
                    job.diarization_enabled
                    and self.inference_backend.supports_workflow(
                        job.diarization_model,
                        job.transcription_model,
                    )
                )

                #-------------------------------------------------------
                # 2) Speaker identification (diarization) with pyannote

                # Helper Functions:

                def overlap_len(ss_start, ss_end, ts_start, ts_end):
                    # ss...: speaker segment start and end in milliseconds (from pyannote)
                    # ts...: transcript segment start and end (from whisper.cpp)
                    # returns overlap percentage, i.e., "0.8" = 80% of the transcript segment overlaps with the speaker segment from pyannote  
                    if ts_end < ss_start: # no overlap, ts is before ss
                        return None

                    if ts_start > ss_end: # no overlap, ts is after ss
                        return 0.0

                    ts_len = ts_end - ts_start
                    if ts_len <= 0:
                        return None

                    # ss & ts have overlap
                    overlap_start = max(ss_start, ts_start) # Whichever starts later
                    overlap_end = min(ss_end, ts_end) # Whichever ends sooner

                    ol_len = overlap_end - overlap_start + 1
                    return ol_len / ts_len

                def short_label(label):
                    return f'S{label[8:]}'  # "SPEAKER_01" > "S01"

                def find_speaker(
                    diarization: list[DiarizationSegment],
                    transcript_start,
                    transcript_end,
                ) -> str:
                    # Looks for the shortest segment in diarization that has at least 80% overlap 
                    # with transcript_start - trancript_end.  
                    # Returns the speaker name if found.
                    # If only an overlap < 80% is found, this speaker name ist returned.
                    # If no overlap is found, an empty string is returned.
                    spkr = ''
                    overlap_found = 0
                    overlap_threshold = 0.8
                    segment_len = 0
                    is_overlapping = False

                    for segment in diarization:
                        t = overlap_len(segment.start_ms, segment.end_ms, transcript_start, transcript_end)
                        if t is None: # we are already after transcript_end
                            break

                        current_segment_len = segment.end_ms - segment.start_ms # Length of the current segment
                        current_segment_spkr = short_label(segment.label)

                        if overlap_found >= overlap_threshold: # we already found a fitting segment, compare length now
                            if (t >= overlap_threshold) and (current_segment_len < segment_len): # found a shorter (= better fitting) segment that also overlaps well
                                is_overlapping = True
                                overlap_found = t
                                segment_len = current_segment_len
                                spkr = current_segment_spkr
                        elif t > overlap_found: # no segment with good overlap yet, take this if the overlap is better then previously found 
                            overlap_found = t
                            segment_len = current_segment_len
                            spkr = current_segment_spkr
                        
                    if job.overlapping and is_overlapping:
                        return f"//{spkr}"
                    else:
                        return spkr

                # Start Diarization:

                if job.diarization_enabled:
                    try:
                        job.status = JobStatus.SPEAKER_IDENTIFICATION
                        self.update_queue_table()

                        self.logn()
                        self.logn(t('start_identifying_speakers'), 'highlight')
                        self.logn(t(f'loading_{diarization_engine}'
                                    if diarization_engine in ('pyannote', 'nemotron')
                                    else 'loading_pyannote'))
                        # self.set_progress(1, 100, speaker_setting)

                        while not remote_workflow_pending:
                            try:
                                diarization_audio = (
                                    tmp_remote_audio_file
                                    if model_uses_remote_backend(
                                        self.inference_backend,
                                        job.diarization_model,
                                    )
                                    else tmp_audio_file
                                )
                                diarization_result = self._run_diarize_subprocess(
                                    diarization_audio, job
                                )
                                diarization = list(diarization_result)
                                break
                            except Exception as err:
                                if self._handle_cuda_fallback(
                                    'pyannote', err, job
                                ):  # 'pyannote' stands for the local diarization
                                    continue
                                raise

                        self._say_if_all_channels_used(job, diarization)

                        if not remote_workflow_pending:
                            # write segments to log file
                            for segment in diarization:
                                line = f'{utils.ms_to_str(transcript_start + segment.start_ms, include_ms=True)} - {utils.ms_to_str(transcript_start + segment.end_ms, include_ms=True)} {segment.label}'
                                self.logn(line, where='file')

                            self.logn()

                    except Exception as e:
                        traceback_str = traceback.format_exc()
                        if str(e) == t('err_user_cancelation') or self.cancel:
                            job.set_canceled(t('err_user_cancelation'))
                            self.update_queue_table()
                            raise Exception(t('err_user_cancelation'))
                        else:
                            job.set_error(f"{t('err_identifying_speakers')}: {e}", traceback_str)
                            self.update_queue_table()
                            raise Exception(job.error_message)

                #-------------------------------------------------------
                # 3) Transcribe with faster-whisper

                if not remote_workflow_pending:
                    job.status = JobStatus.TRANSCRIPTION
                    self.update_queue_table()

                    self.logn()
                    self.logn(t('start_transcription'), 'highlight')
                    self.logn(t('loading_whisper'))

                info = None
                transcription_success = False
                while True:
                    retry_cuda = False

                    # prepare transcript html
                    d = AdvancedHTMLParser.AdvancedHTMLParser()
                    d.parseStr(default_html)                

                    # add audio file path:
                    tag = d.createElement("meta")
                    tag.name = "audio_source"
                    tag.content = job.audio_file
                    d.head.appendChild(tag)

                    # add app version:
                    """ # removed because not really necessary
                    tag = d.createElement("meta")
                    tag.name = "noScribe_version"
                    tag.content = app_version
                    d.head.appendChild(tag)
                    """

                    #add WordSection1 (for line numbers in MS Word) as main_body
                    main_body = d.createElement('div')
                    main_body.addClass('WordSection1')
                    d.body.appendChild(main_body)

                    # header               
                    p = d.createElement('p')
                    p.setStyle('font-weight', '600')
                    p.appendText(Path(job.audio_file).stem) # use the name of the audio file (without extension) as the title
                    main_body.appendChild(p)

                    # subheader
                    p = d.createElement('p')
                    s = d.createElement('span')
                    s.setStyle('color', '#909090')
                    s.setStyle('font-size', '0.8em')
                    s.appendText(t('doc_header', version=app_version))
                    br = d.createElement('br')
                    s.appendChild(br)

                    s.appendText(t('doc_header_audio', file=job.audio_file))
                    br = d.createElement('br')
                    s.appendChild(br)

                    s.appendText(f'({html.escape(option_info, quote=False)})')

                    p.appendChild(s)
                    main_body.appendChild(p)

                    p = d.createElement('p')
                    main_body.appendChild(p)

                    speaker = ''          # raw diarization label (identity)
                    speaker_disp = ''     # name or number it is written under (display / anchor)
                    # A retry after a CUDA error writes the document afresh, so the
                    # order in which speakers appear is counted afresh too.
                    job.speaker_name_map = {}
                    prev_speaker = ''
                    last_auto_save = datetime.datetime.now()

                    def save_doc():
                        nonlocal last_auto_save
                        txt = ''
                        if job.output_format == 'html':
                            txt = d.asHTML()
                        elif job.output_format == 'txt':
                            txt = utils.html_to_text(d.asHTML(), use_only_body=True)
                        elif job.output_format == 'vtt':
                            txt = utils.html_to_webvtt(d.asHTML(), media_path=job.audio_file)
                        else:
                            raise TypeError(f'Invalid file type "{job.output_format}".')
                        try:
                            if txt != '':
                                with open(job.transcript_file, 'w', encoding="utf-8") as f:
                                    f.write(txt)
                                    f.flush()
                                last_auto_save = datetime.datetime.now()
                        except Exception:
                            # other error while saving, maybe the file is already open in Word and cannot be overwritten
                            # try saving to a different filename
                            try:
                                job.transcript_file = utils.create_unique_filenames([Path(job.transcript_file)])[0]
                            except RuntimeError as e:
                                # File name already exists and a new one could not
                                # be found.
                                raise RuntimeError(t('rescue_saving_failed')) from e

                            # `job.transcript_file` is for sure a `Path` here as we
                            # called `create_unique_filenames`.
                            job.transcript_file.write_text(txt, encoding="utf-8")

                            self.logn()
                            self.logn(t('rescue_saving', file=job.transcript_file), 'error', link=f'file://{job.transcript_file}')
                            last_auto_save = datetime.datetime.now()

                    # Prepare VAD data locally for pause adjustment (audio is
                    # 16 kHz mono after conversion by PyAV).
                    vad_threshold = self.worker_settings.vad_threshold
                    sampling_rate = 16000
                    audio_array = decode_audio(tmp_audio_file, sampling_rate=sampling_rate)
                    duration = audio_array.shape[0] / sampling_rate
                    try:
                        vad_parameters = VadOptions(min_silence_duration_ms=500,
                                                    threshold=vad_threshold,
                                                    speech_pad_ms=0)
                    except TypeError:
                        vad_parameters = VadOptions(min_silence_duration_ms=500,
                                                    onset=vad_threshold,
                                                    speech_pad_ms=0)
                    speech_chunks = get_speech_timestamps(audio_array, vad_parameters)
                    # Pause adjustment only needs timestamps and duration from here on.
                    del audio_array

                    def adjust_for_pause(segment):
                        """Adjusts start and end of segment if it falls into a pause
                        identified by the VAD"""
                        pause_extend = 0.2  # extend the pauses by 200ms to make the detection more robust

                        original_start = segment.start
                        original_end = segment.end

                        # iterate through the pauses and adjust segment boundaries accordingly
                        for i in range(0, len(speech_chunks)):
                            pause_start = (speech_chunks[i]['end'] / sampling_rate) - pause_extend
                            if i == (len(speech_chunks) - 1):
                                pause_end = duration + pause_extend # last segment, pause till the end
                            else:
                                pause_end = (speech_chunks[i+1]['start']  / sampling_rate) + pause_extend

                            if pause_start > segment.end:
                                break  # we moved beyond the segment, stop going further
                            if segment.start > pause_start and segment.start < pause_end:
                                segment.start = pause_end - pause_extend
                            if segment.end > pause_start and segment.end < pause_end:
                                segment.end = pause_start + pause_extend

                        # Safety check: if pause adjustments caused start >= end
                        # (e.g. short segment fully inside a pause), revert to
                        # original boundaries to avoid negative durations (#253)
                        if segment.start >= segment.end:
                            segment.start = original_start
                            segment.end = original_end

                        return segment
                                    
                    # Run Faster-Whisper in a spawned subprocess and stream segments
                    last_segment_end = 0
                    last_timestamp_ms = 0
                    first_segment = True
                    initial_document = d.asHTML()

                    def reset_transcript():
                        nonlocal main_body, p, speaker, speaker_disp, prev_speaker
                        nonlocal last_segment_end, last_timestamp_ms, first_segment
                        d.parseStr(initial_document)
                        main_body = d.getElementsByClassName('WordSection1')[0]
                        p = main_body.lastElementChild
                        speaker = speaker_disp = prev_speaker = ''
                        last_segment_end = last_timestamp_ms = 0
                        first_segment = True
                        job.speaker_name_map = {}
                        job.has_partial_transcript = False
                        # A server that retries the transcription streams it again
                        # from the start; the first attempt must not be checked.
                        voice_segments.clear()

                    # For noScribe.voice_check: every segment as streamed, with the
                    # speaker it was written under and whether it only inherited
                    # that speaker because the diarization was silent there.
                    voice_segments = []

                    def on_segment(segment: TranscriptionSegment, speaker_override=None):
                        """Write one segment. With speaker_override the transcript is
                        being written a second time (check_voices): the speaker is
                        given, and log, autosave and progress stay quiet."""
                        nonlocal first_segment, last_segment_end, last_timestamp_ms, p, speaker, speaker_disp, prev_speaker
                        quiet = speaker_override is not None
                        say = (lambda *args, **kwargs: None) if quiet else self.log
                        sayn = (lambda *args, **kwargs: None) if quiet else self.logn
                        # Empty segments must not create speaker labels, pauses,
                        # or autosaves that look like a meaningful transcript.
                        if not segment.text or not segment.text.strip():
                            return

                        as_streamed = _segment_dict(segment)  # before the pause adjustment
                        segment = adjust_for_pause(segment)

                        # get time of the segment in milliseconds
                        start = round(segment.start * 1000.0)
                        end = round(segment.end * 1000.0)
                        # Restore the converted clip's actual media position.
                        orig_audio_start = transcript_start + start
                        orig_audio_end = transcript_start + end

                        if job.timestamps:
                            ts = utils.ms_to_str(orig_audio_start)
                            ts = f'[{ts}]'

                        # check for pauses and mark them in the transcript
                        if (job.pause > 0) and (start - last_segment_end >= job.pause * 1000): # (more than x seconds with no speech)
                            pause_len = round((start - last_segment_end)/1000)
                            if pause_len >= 60: # longer than 60 seconds
                                pause_str = ' ' + t('pause_minutes', minutes=round(pause_len/60))
                            elif pause_len >= 10: # longer than 10 seconds
                                pause_str = ' ' + t('pause_seconds', seconds=pause_len)
                            else: # less than 10 seconds
                                pause_str = ' (' + (pause_marker * pause_len) + ')'

                            if first_segment:
                                pause_str = pause_str.lstrip() + ' '

                            orig_audio_start_pause = transcript_start + last_segment_end
                            orig_audio_end_pause = transcript_start + start
                            a = d.createElement('a')
                            a.name = f'ts_{orig_audio_start_pause}_{orig_audio_end_pause}_{speaker_disp}'
                            a.appendText(pause_str)
                            p.appendChild(a)
                            say(pause_str)
                            if first_segment:
                                sayn()
                                sayn()
                        last_segment_end = end

                        # write text to the doc
                        # diarization (speaker detection)?
                        seg_text = segment.text
                        seg_html = html.escape(seg_text, quote=False)

                        if job.diarization_enabled:
                            # Speaker *identity* (change detection, overlap marker)
                            # is decided on the raw diarization label; the mapped
                            # user name is only for display. Keeping them apart
                            # means two speakers who were given the same name still
                            # start separate paragraphs, and a name that happens to
                            # begin with "//" is not mistaken for the overlap marker.
                            new_speaker = find_speaker(diarization, start, end) if speaker_override is None else speaker_override
                            new_speaker_disp = self._apply_speaker_name(new_speaker, job)
                            if (speaker != new_speaker) and (new_speaker != ''): # speaker change
                                if new_speaker[:2] == '//': # is overlapping speech, create no new paragraph
                                    prev_speaker = speaker
                                    speaker = new_speaker
                                    speaker_disp = new_speaker_disp
                                    seg_text = f' {speaker_disp}:{seg_text}'
                                    seg_html = html.escape(seg_text, quote=False)
                                elif (speaker[:2] == '//') and (new_speaker == prev_speaker): # was overlapping speech and we are returning to the previous speaker
                                    speaker = new_speaker
                                    speaker_disp = new_speaker_disp
                                    seg_text = f'//{seg_text}'
                                    seg_html = html.escape(seg_text, quote=False)
                                else: # new speaker, not overlapping
                                    if speaker[:2] == '//': # was overlapping speech, mark the end
                                        last_elem = p.lastElementChild
                                        if last_elem:
                                            last_elem.appendText('//')
                                        else:
                                            p.appendText('//')
                                        say('//')
                                    p = d.createElement('p')
                                    main_body.appendChild(p)
                                    if not first_segment:
                                        sayn()
                                        sayn()
                                    speaker = new_speaker
                                    speaker_disp = new_speaker_disp
                                    # add timestamp
                                    if job.timestamps:
                                        seg_html = f'{speaker_disp}: <span style="color: {timestamp_color}" >{ts}</span>{html.escape(seg_text, quote=False)}'
                                        seg_text = f'{speaker_disp}: {ts}{seg_text}'
                                        last_timestamp_ms = start
                                    else:
                                        if job.output_format != 'vtt': # in vtt files, speaker names are added as special voice tags so skip this here
                                            seg_text = f'{speaker_disp}:{seg_text}'
                                            seg_html = html.escape(seg_text, quote=False)
                                        else:
                                            seg_html = html.escape(seg_text, quote=False).lstrip()
                                            seg_text = f'{speaker_disp}:{seg_text}'
                                        
                            else: # same speaker
                                if job.timestamps:
                                    if (start - last_timestamp_ms) > timestamp_interval:
                                        seg_html = f' <span style=\"color: {timestamp_color}\" >{ts}</span>{html.escape(seg_text, quote=False)}'
                                        seg_text = f' {ts}{seg_text}'
                                        last_timestamp_ms = start
                                    else:
                                        seg_html = html.escape(seg_text, quote=False)

                        else: # no speaker detection
                            if job.timestamps and (first_segment or (start - last_timestamp_ms) > timestamp_interval):
                                seg_html = f' <span style=\"color: {timestamp_color}\" >{ts}</span>{html.escape(seg_text, quote=False)}'
                                seg_text = f' {ts}{seg_text}'
                                last_timestamp_ms = start
                            else:
                                seg_html = html.escape(seg_text, quote=False)
                            # avoid leading whitespace in first paragraph
                            if first_segment:
                                seg_text = seg_text.lstrip()
                                seg_html = seg_html.lstrip()

                        # Create bookmark with audio timestamps start to end and add the current segment.
                        a_html = f'<a name=\"ts_{orig_audio_start}_{orig_audio_end}_{speaker_disp}\" >{seg_html}</a>'
                        a = d.createElementFromHTML(a_html)
                        p.appendChild(a)

                        # Keep the live transcript visible without persisting its
                        # contents in the job log. Count only the original text,
                        # before speaker labels and timestamps were added.
                        say(seg_text, where='screen')
                        sayn(
                            f'Segment received: start={utils.ms_to_str(orig_audio_start, include_ms=True)} '
                            f'end={utils.ms_to_str(orig_audio_end, include_ms=True)} '
                            f'chars={len(segment.text)}',
                            where='file',
                        )
                        
                        first_segment = False
                        if quiet:
                            return
                        inherited = job.diarization_enabled and new_speaker == ''
                        voice_segments.append((as_streamed, speaker, inherited))

                        # auto save periodically
                        nonlocal last_auto_save
                        if auto_save:
                            if (datetime.datetime.now() - last_auto_save).total_seconds() > 5:
                                save_doc()
                                job.has_partial_transcript = True

                        # per-segment progress based on total duration
                        try:
                            progr = round((segment.end/duration) * 100)
                            self.set_progress(3, progr, speaker_setting)
                        except Exception:
                            pass

                    def check_voices():
                        """Second look at every passage's speaker (noScribe.voice_check).

                        Runs when the transcript is complete, so nothing here can
                        cost a finished job: on any failure the transcript stays
                        as the diarization alone had it.
                        """
                        nonlocal first_segment, main_body
                        turns = [{'start': turn.start_ms, 'end': turn.end_ms, 'label': short_label(turn.label)}
                                 for turn in diarization]
                        evidence = self._voice_evidence(diarization_result, job, tmp_audio_file, turns, short_label)
                        if evidence is None or len(evidence.labels) < 2 or not voice_segments:
                            return
                        if self.cancel:  # Stop came just before: start nothing
                            raise Exception(t('err_user_cancelation'))
                        save_doc()  # the transcript as it stands, before anything is touched
                        self.logn()
                        self.logn()
                        self.logn(t('voice_check_start'))
                        passages, moves = voice_check.relabel(voice_segments, turns, evidence)
                        if moves:
                            # Write the transcript again from the top, header kept.
                            written = d.asHTML()
                            # Names go to the voices in the order they are first
                            # heard, as everywhere (the user enters them in that
                            # order), and the check may have changed who that is.
                            # But a voice the check brings in beyond the names given
                            # must not take one from a voice that had it: with two
                            # names for S00 and S01, a passage moved to a third label
                            # would take the second name and leave the speaker the
                            # user saw under it unnamed. So the voices that had a
                            # name, and as many newcomers as names are left over,
                            # share the names in the order heard; the other
                            # newcomers are numbered after them.
                            names_given = job.speaker_name_map
                            names = job.speaker_names or []
                            reset_transcript()
                            try:
                                heard = list(dict.fromkeys(s.lstrip('/') for _, s in passages if s.lstrip('/')))
                                named = {label for label, name in names_given.items() if name in names}
                                newcomers = [label for label in heard if label not in named]
                                free = max(0, len(names) - (len(heard) - len(newcomers)))
                                lead = named | set(newcomers[:free])
                                job.speaker_name_map = {}
                                for label in [l for l in heard if l in lead] + newcomers[free:]:
                                    self._apply_speaker_name(label, job, warn=False)
                                for passage, written_under in passages:
                                    if self.cancel:
                                        raise Exception(t('err_user_cancelation'))
                                    on_segment(TranscriptionSegment.from_mapping(passage), written_under)
                            except Exception:
                                job.speaker_name_map = names_given
                                # Half a rewrite is worse than none: put back what was
                                # there. Of the writer's state only first_segment is
                                # still read (it decides whether the file is saved).
                                d.parseStr(written)
                                main_body = d.getElementsByClassName('WordSection1')[0]
                                first_segment = False  # there is a transcript: save it
                                raise
                            if len(names_given) <= len(names) < len(job.speaker_name_map):
                                # More voices than names, and news: the rewrite
                                # brought one in. Said only now that it stands.
                                self.logn(t('warn_speaker_names_more_speakers', n_names=len(names)), 'error')
                            # What moved, under the names it was and is written with --
                            # where and how long, not what was said: the log file
                            # keeps no transcript text.
                            def shown(label, mapping):
                                return ('//' if label.startswith('//') else '') + mapping.get(label.lstrip('/'), label.lstrip('/'))
                            def at(seconds):
                                return utils.ms_to_str(transcript_start + round(seconds * 1000))
                            for passage, before, after in moves:
                                self.logn(f"voice check: {at(passage['start'])} "
                                          f"{shown(before, names_given)} -> {shown(after, job.speaker_name_map)} "
                                          f"end={at(passage['end'])} chars={len(passage['text'].strip())}", where='file')
                        self.logn(t('voice_check_done', count=len(moves)))

                    def run_voice_check():
                        """check_voices(), where a failure costs only the check.

                        The transcript is complete by now, so Stop -- pressed
                        during the check, which can take minutes, or just before
                        it -- ends the check (its worker is already terminated)
                        and the job finishes with the speakers as diarized."""
                        if not (diarization and voice_check.enabled(get_config('voice_check', 'True'))):
                            return
                        try:
                            check_voices()
                        except Exception as err:
                            self.logn(f'Voice check skipped: {err}', where='file')
                            if self.cancel:
                                self.logn(t('voice_check_canceled'))
                            else:
                                self.logn(traceback.format_exc(), where='file')
                                self.logn(t('voice_check_skipped'))
                    
                    try:
                        transcription_audio = (
                            tmp_remote_audio_file
                            if model_uses_remote_backend(
                                self.inference_backend,
                                job.transcription_model,
                            )
                            else tmp_audio_file
                        )
                        if remote_workflow_pending:
                            remote_workflow_result = self._run_remote_workflow(
                                transcription_audio,
                                job,
                                on_segment=on_segment,
                                diarization=diarization,
                                transcript_start=transcript_start,
                                on_reset=reset_transcript,
                            )
                            # What the server's diarization brought besides its
                            # turns (Nemotron's probabilities), for the voice check.
                            diarization_result = remote_workflow_result.diarization
                            info = remote_workflow_result.transcription_info
                            if info is None:
                                raise InferenceWorkerError(
                                    'Remote workflow returned no transcription metadata.'
                                )
                        else:
                            info = self._run_whisper_subprocess_stream(
                                transcription_audio, job, on_segment,
                                diarization=diarization_result,
                                **({'on_reset': reset_transcript} if model_uses_remote_backend(
                                    self.inference_backend, job.transcription_model) else {}),
                            )
                        if first_segment:
                            raise ValueError(t('err_empty_transcript'))
                        run_voice_check()
                        transcription_success = True
                        # if self.cancel:
                        #    raise Exception(t('err_user_cancelation')) 
                        
                        job.has_partial_transcript = False # transcript is finished
                        self.logn()
                        self.logn()
                        self.logn(t('transcription_finished'), 'highlight')
                    except Exception as err:
                        if self._handle_cuda_fallback(
                            'whisper', err, job
                        ):
                            retry_cuda = True
                        else:
                            raise
                    finally:
                        if not first_segment:
                            save_doc()
                            job.has_partial_transcript = job.status != JobStatus.FINISHED
                            # A canceled or failed job saves its transcript under
                            # the same numbers, so it needs the key just as much.
                            if job.speaker_name_map and not retry_cuda:
                                # On a line of its own, after a transcript that
                                # may have stopped mid-line.
                                self.logn(where='file')
                                self.logn(self._speaker_key(job), where='file')
                        else:
                            job.has_partial_transcript = False
                        if transcription_success:
                            if job.transcript_file != orig_transcript_file: # used alternative filename because saving under the initial name failed
                                self.logn(
                                    t('rescue_saving', file=job.transcript_file),
                                    link=f'file://{job.transcript_file}'
                                )
                            else:
                                self.logn(
                                    t('transcription_saved', file=job.transcript_file),
                                    link=f'file://{job.transcript_file}'
                                )
                    if retry_cuda:
                        continue
                    else:
                        break

                # log duration of the whole process
                proc_time = datetime.datetime.now() - proc_start_time
                proc_seconds = "{:02d}".format(int(proc_time.total_seconds() % 60))
                proc_time_str = f'{int(proc_time.total_seconds() // 60)}:{proc_seconds}' 
                self.logn(t('trancription_time', duration=proc_time_str)) 
            finally:
                self.log_file.close()
                self.log_file = None

        finally:
            # hide progress
            self.set_progress(0, 0)
            
    def create_job(self, enqueue=False):
        try:
            # A fixed speaker count is known up front and the user is present at
            # Start / Add-to-queue. Entering names is optional (leaving the field
            # empty just numbers the speakers S00, S01, ...), but IF names are given their
            # count must match the speaker count, else they would be mis-assigned
            # — so ask only when names were entered and the count disagrees. With
            # "auto" the count is not known yet, so that case is only noted in the
            # log at runtime (see _apply_speaker_name).
            speaker_sel = self.option_menu_speaker.get()
            speaker_names = parse_speaker_names(self.entry_speaker_names.get())
            if speaker_names and speaker_sel.isdigit() and len(speaker_names) != int(speaker_sel):
                if not tk.messagebox.askyesno(title='noScribe', message=t(
                        'ask_speaker_names_count',
                        n_names=len(speaker_names), n_speakers=speaker_sel)):
                    return

            show_queue_tab = enqueue
            # Collect transcription options from UI
            new_queue = self.collect_transcription_options()
            
            # Confirm override if output file conflicts with jobs in queue
            for job in new_queue.jobs:
                if self.queue.has_output_conflict(job.transcript_file):
                    if not confirm_output_override(self.queue, job.transcript_file):
                        return
                    else:
                        break

            # Add the jobs to the queue
            for job in new_queue.jobs:
                self.queue.add_job(job)            
                if not enqueue and not self.queue.is_running(): # Start transcription worker with the queue
                    wkr = Thread(target=self.transcription_worker, kwargs={"start_job_index": len(self.queue.jobs) - 1}, daemon=True)
                    self._worker_threads.append(wkr)
                    wkr.start()
                    enqueue = True
                else: # just add it to the queue
                    show_queue_tab = True
                    self.logn()
                    self.logn(t('queue_added_job', audio_file=os.path.basename(job.audio_file)), 'highlight')
            
            self.update_queue_table()
            if show_queue_tab:
                try:
                    self.tabview.set(self.tabview._name_list[1]) # Switch to queue tab for visual feedback
                except Exception:
                    pass
                            
        except (ValueError, FileNotFoundError) as e:
            # Handle validation errors from collect_transcription_options
            self.logn(str(e), 'error')
            tk.messagebox.showerror(title='noScribe', message=str(e))
        except Exception as e:
            # Handle unexpected errors
            self.logn(f'Error starting transcription: {str(e)}', 'error')
            tk.messagebox.showerror(title='noScribe', message=f'Error starting transcription: {str(e)}')

    def _model_engine(self, model: ModelRef, default: str) -> str:
        """The engine a model runs on ('whisper', 'pyannote', 'nemotron')."""
        try:
            return self.inference_backend.get_model(model).engine or default
        except Exception:
            return default

    def _model_display_name(self, model: ModelRef) -> str | None:
        try:
            return self.inference_backend.get_model(model).display_name
        except Exception:
            return None

    def _voice_evidence(self, diarization_result, job, tmp_audio_file, turns, short_label):
        """The voice check's second opinion, from what the diarization brought: a
        model's own speaker probabilities (local-nemotron's, here or on a
        server), else the speaker centroids a local diarization plugin returns
        under its own backend ID (local-pyannote does), against which the voice
        of every passage is then embedded by a second call to the same plugin.
        None for centroids from a server, which that call would send the audio
        to again, and for a diarization with neither."""
        extensions = getattr(diarization_result, 'extensions', None) or {}
        probabilities = (extensions.get(LOCAL_NEMOTRON_BACKEND) or {}).get('probabilities')
        if probabilities:
            from .nemotron_mp_worker import decode_probabilities
            named = {turn['label'] for turn in turns}
            return voice_check.Probabilities(
                decode_probabilities(probabilities),
                {short_label(label): column for column, label in enumerate(probabilities['columns'])
                 if short_label(label) in named},
                probabilities['frame_s'])
        model = job.diarization_model
        if model_uses_remote_backend(self.inference_backend, model):
            return None
        centroids = (extensions.get(model.backend_id) or {}).get('centroids') or {}
        return voice_check.Voice(
            {short_label(k): v for k, v in centroids.items()},
            lambda spans: self._run_voice_embeddings(tmp_audio_file, job, spans))

    def _run_voice_embeddings(self, tmp_audio_file: str, job, spans):
        """One speaker embedding per [start_s, end_s] span, for noScribe.voice_check.

        A second, short call to the diarization plugin, with `embed_spans` under
        its backend ID: the embedding model lives in its worker, and the spans
        only exist once the transcript does. A failure raises, and
        run_voice_check() keeps it from costing the job."""
        backend_id = job.diarization_model.backend_id
        request = DiarizationRequest(
            audio_path=tmp_audio_file,
            model=job.diarization_model,
            extensions={backend_id: {'embed_spans': spans}},
        )

        progress_open = False  # logr leaves its progress line without a line end

        def close_progress() -> None:
            nonlocal progress_open
            if progress_open:
                self.logn()
                progress_open = False

        def log_message(level: str, message: str) -> None:
            close_progress()
            self.logn('PyAnnote: ' + message, where='file')

        def update_progress(step: str, percent: int) -> None:
            nonlocal progress_open
            self.logr(f'{step}: {percent}%')
            progress_open = True

        try:
            result = self.inference_backend.diarize(
                request,
                on_log=log_message,
                on_progress=update_progress,
                is_cancelled=lambda: self.cancel,
                **({'device_override': 'cpu'} if job.pyannote_cpu_fallback else {}),
            )
        finally:
            close_progress()
        return (result.extensions.get(backend_id) or {}).get('embeddings') or []

    def _handle_cuda_fallback(self, component: str, error: Exception, job: TranscriptionJob) -> bool:
        """Automatically retry the affected component once on CPU for this job."""
        # Cancellation is never a failed retry, even if an earlier GPU attempt
        # failed. Parent-side errors (e.g. saving segments) are not GPU errors.
        if getattr(self, 'cancel', False) or str(error) == t('err_user_cancelation'):
            return False
        if component in job.gpu_errors:
            raise WorkerRetryError(job.gpu_errors[component], error) from error
        if not isinstance(error, WorkerError) or not error.allows_cpu_retry:
            return False

        registry = getattr(self, 'inference_backend', None)
        engine = component
        if registry is not None:
            model = job.diarization_model if component == 'pyannote' else job.transcription_model
            expected_backends = LOCAL_DIARIZATION_BACKENDS if component == 'pyannote' else {LOCAL_WHISPER_BACKEND: 'whisper'}
            if model.backend_id not in expected_backends:
                return False
            if registry.get(model.backend_id).settings.device != 'auto':
                return False
            engine = expected_backends[model.backend_id]

        if component == 'pyannote':
            if (registry is None and force_pyannote_cpu) or job.pyannote_cpu_fallback:
                return False
            job.pyannote_cpu_fallback = True
        elif component == 'whisper':
            if (registry is None and force_whisper_cpu) or job.whisper_cpu_fallback:
                return False
            job.whisper_cpu_fallback = True
        else:
            return False

        job.gpu_errors[component] = error
        if error.classification == 'worker_crash':
            message = t('gpu_worker_crash_retry',
                        component={'pyannote': 'PyAnnote', 'nemotron': 'Nemotron'}.get(engine, 'Whisper'),
                        exitcode=error.exitcode, stage=error.stage,
                        option=f'force_{engine}_cpu')
        else:
            message = t(f'{engine}_cuda_retry')
        self.logn(message, 'highlight')
        return True

    def _run_whisper_subprocess_stream(self, tmp_audio_file: str, job, on_segment, diarization=None, on_reset=None):
        """Run Faster-Whisper through the UI-independent local backend."""
        request = TranscriptionRequest(
            audio_path=tmp_audio_file,
            model=job.transcription_model,
            language=job.language,
            multilingual=job.multilingual,
            include_disfluencies=job.disfluencies,
            diarization=diarization,
        )

        def mark_transcription_started() -> None:
            if job.status == JobStatus.WAITING_FOR_SERVER:
                job.status = JobStatus.TRANSCRIPTION
                self.update_queue_table()

        def log_message(level: str, message: str) -> None:
            mark_transcription_started()
            self.logn(message, 'error' if level == 'error' else None)

        def update_progress(percent: float, detail: str | None) -> None:
            mark_transcription_started()
            self.set_progress(3, percent, _job_speaker_setting(job))

        def show_status(message_id: str, params: dict, level: str) -> None:
            if message_id == 'server_queue_wait':
                if job.status != JobStatus.WAITING_FOR_SERVER:
                    job.status = JobStatus.WAITING_FOR_SERVER
                    self.update_queue_table()
            else:
                mark_transcription_started()
            message = t(message_id, **params)
            self.logn(message, 'error' if level == 'error' else None)

        def stream_segment(segment: TranscriptionSegment) -> None:
            mark_transcription_started()
            on_segment(segment)

        try:
            return self.inference_backend.transcribe(
                request,
                on_segment=stream_segment,
                on_log=log_message,
                on_status=show_status,
                on_progress=update_progress,
                is_cancelled=lambda: self.cancel,
                **({'device_override': 'cpu'} if job.whisper_cpu_fallback else {}),
                **({'on_reset': on_reset} if on_reset is not None else {}),
            )
        except (InferenceWorkerError, WorkerError) as error:
            if getattr(error, 'user_message_id', None):
                self.logn(_gui_error_message(error), 'error')
                self.logn(f'Transcription failed: {error}', where='file')
                print(f'Transcription failed: {error}', file=sys.stderr)
            else:
                self.logn(f'Transcription failed: {error}', 'error')
            if error.trace:
                self.logn(error.trace, where='file')
            raise

    def _run_remote_workflow(
        self,
        tmp_audio_file: str,
        job,
        *,
        on_segment,
        diarization: list[DiarizationSegment],
        transcript_start: int | None = None,
        on_reset=lambda: None,
    ):
        """Run diarization and transcription with one queued remote upload."""
        name = self._diarization_name(job)
        request = InferenceWorkflowRequest(
            audio_path=tmp_audio_file,
            diarization=DiarizationRequest(
                audio_path=tmp_audio_file,
                model=job.diarization_model,
                num_speakers=job.num_speakers,
            ),
            transcription=TranscriptionRequest(
                audio_path=tmp_audio_file,
                model=job.transcription_model,
                language=job.language,
                multilingual=job.multilingual,
                include_disfluencies=job.disfluencies,
            ),
        )

        def handle_event(event: dict) -> None:
            event_type = event.get('type')
            operation = event.get('operation')
            if event_type == 'task_started':
                if operation == 'diarization':
                    job.status = JobStatus.SPEAKER_IDENTIFICATION
                    self.update_queue_table()
                elif operation == 'transcription':
                    if event.get('retry'):
                        on_reset()
                    job.status = JobStatus.TRANSCRIPTION
                    self.update_queue_table()
                    self.logn()
                    self.logn(t('start_transcription'), 'highlight')
                    self.logn(t('loading_whisper'))
            elif event_type == 'status':
                message_id = str(event.get('message_id') or '')
                params = event.get('params') or {}
                if message_id == 'server_queue_wait':
                    if job.status != JobStatus.WAITING_FOR_SERVER:
                        job.status = JobStatus.WAITING_FOR_SERVER
                        self.update_queue_table()
                    self.logr(t(message_id, **params))
                elif message_id == 'streaming_audio' \
                        and job.status == JobStatus.WAITING_FOR_SERVER:
                    # Replace the live queue-position line once uploading starts.
                    self.logr(t(message_id, **params))
                    self.logn()
                elif message_id:
                    self.logn(
                        t(message_id, **params),
                        'error' if event.get('level') == 'error' else None,
                    )
            elif event_type == 'log':
                message = str(event.get('msg') or '')
                if operation == 'diarization':
                    self.logn(f'{name} ' + message, where='file')
                else:
                    self.logn(
                        message,
                        'error' if event.get('level') == 'error' else None,
                    )
            elif event_type == 'progress' and event.get('pct') is not None:
                percent = float(event['pct'])
                if operation == 'diarization':
                    step = str(event.get('step') or '')
                    self.logr(f'{step}: {int(percent)}%')
                    if step == 'segmentation':
                        self.set_progress(
                            2,
                            percent * 0.3,
                            _job_speaker_setting(job),
                        )
                    elif step == 'embeddings':
                        self.set_progress(
                            2,
                            30 + (percent * 0.7),
                            _job_speaker_setting(job),
                        )
                    elif step == 'diarization':  # a worker without steps reports the whole
                        self.set_progress(2, percent, _job_speaker_setting(job))
                elif operation == 'transcription':
                    self.set_progress(3, percent, _job_speaker_setting(job))

        def receive_diarization(segments) -> None:
            offset = job.start if transcript_start is None else transcript_start
            diarization[:] = segments
            self._say_if_all_channels_used(job, diarization)
            for segment in diarization:
                line = f'{utils.ms_to_str(offset + segment.start_ms, include_ms=True)} - {utils.ms_to_str(offset + segment.end_ms, include_ms=True)} {segment.label}'
                self.logn(line, where='file')
            self.logn()

        return self.inference_backend.run_workflow(
            request,
            on_event=handle_event,
            on_transcription_segment=on_segment,
            on_diarization_result=receive_diarization,
            is_cancelled=lambda: self.cancel,
        )

    def _diarization_name(self, job) -> str:
        """The diarization engine as the log names it."""
        return {'nemotron': 'Nemotron'}.get(self._model_engine(job.diarization_model, 'pyannote'), 'PyAnnote')

    def _say_if_all_channels_used(self, job, diarization) -> None:
        """Nemotron has eight speaker channels and folds any further voice into
        them, without knowing it; with all eight in use, say so."""
        if (self._model_engine(job.diarization_model, 'pyannote') == 'nemotron'
                and len({segment.label for segment in diarization}) >= 8):
            self.logn(t('nemotron_all_speakers'), 'highlight')

    def _run_diarize_subprocess(self, tmp_audio_file: str, job):
        """Run the diarization plugin (Pyannote, Nemotron, a server) through the
        UI-independent backend."""
        request = DiarizationRequest(
            audio_path=tmp_audio_file,
            model=job.diarization_model,
            num_speakers=job.num_speakers,
        )
        name = self._diarization_name(job)

        def log_message(level: str, message: str) -> None:
            self.logn(f'{name}: ' + message, where='both' if level == 'info' else 'file')

        def update_progress(step: str, percent: int) -> None:
            self.logr(f'{step}: {percent}%')
            if step == 'segmentation':
                self.set_progress(2, percent * 0.3, _job_speaker_setting(job))
            elif step == 'embeddings':
                self.set_progress(2, 30 + (percent * 0.7), _job_speaker_setting(job))
            elif step == 'diarization':  # a worker without steps reports the whole
                self.set_progress(2, percent, _job_speaker_setting(job))

        try:
            return self.inference_backend.diarize(
                request,
                on_log=log_message,
                on_progress=update_progress,
                is_cancelled=lambda: self.cancel,
                **({'device_override': 'cpu'} if job.pyannote_cpu_fallback else {}),
            )
        except (InferenceWorkerError, WorkerError) as error:
            if getattr(error, 'user_message_id', None):
                self.logn(_gui_error_message(error), 'error')
                self.logn(f'{name} error: {error}', where='file')
                print(f'{name} error: {error}', file=sys.stderr)
            else:
                self.logn(f'{name} error: {error}', 'error')
            if error.trace:
                self.logn(error.trace, where='file')
            raise

    def on_closing(self):
        # (see: https://stackoverflow.com/questions/111155/how-do-i-handle-the-window-close-event-in-tkinter)
        global force_pyannote_cpu
        global force_whisper_cpu
        #if messagebox.askokcancel("Quit", "Do you want to quit?"):

        # Stop all running jobs:
        try:
            if not self.on_queue_stop(ask_before_canceling=True):
                return # user has aborted cancelation of waiting jobs
        except:
            pass

        # Signal shutdown and try to stop background activity gracefully
        self._shutting_down = True
        self.cancel = True
        try:
            # Stop the backend-owned inference child, if present.
            try:
                self.inference_backend.close()
            except Exception:
                pass

            # Terminate ffmpeg if currently converting
            try:
                if getattr(self, "_ffmpeg_proc", None):
                    self._ffmpeg_proc.close()
            except Exception as e:
                raise Exception(t('err_user_cancelation')) from e
            finally:
                self._ffmpeg_proc = None

            # Join worker threads briefly to give them a chance to exit
            try:
                for th in list(getattr(self, "_worker_threads", [])):
                    try:
                        th.join(timeout=2.0)
                    except Exception:
                        pass
            except Exception:
                pass
        except Exception:
            pass

        # remember some settings for the next run
        try:
            self.save_ui_state()
        finally:
            try:
                self.quit()
            except Exception:
                pass
            self.destroy()


class HeadlessApp(App):
    def __init__(self):
        # Do not initialize Tk/CTk to avoid DISPLAY requirements
        _init_app_state(self)
        self._headless = True
        for error in self.remote_backend_registration_errors:
            print(_remote_backend_error_details(error), file=sys.stderr)

    def __getattr__(self, name):
        # Avoid Tk attribute delegation recursion when CTk isn't initialized
        raise AttributeError(name)


def _cleanup_app(app):
    """Cleanup app instance for proper process exit in CLI mode."""
    try:
        # Signal shutdown to stop background activity
        app._shutting_down = True
        app.cancel = True

        # Stop the backend-owned inference child, if present.
        try:
            app.inference_backend.close()
        except Exception:
            pass

        # Terminate ffmpeg if currently converting
        if getattr(app, "_ffmpeg_proc", None) is not None:
            try:
                if app._ffmpeg_proc.poll() is None:
                    app._ffmpeg_proc.terminate()
                    app._ffmpeg_proc.wait(timeout=1.0)
            except Exception:
                try:
                    app._ffmpeg_proc.kill()
                except Exception:
                    pass
            finally:
                app._ffmpeg_proc = None

        # Join worker threads briefly
        for th in list(getattr(app, "_worker_threads", [])):
            try:
                th.join(timeout=0.5)
            except Exception:
                pass
    except Exception:
        pass

    if not getattr(app, '_headless', False):
        try:
            app.quit()
        except Exception:
            pass
        try:
            app.destroy()
        except Exception:
            pass

def run_cli_mode(args):
    """Run noScribe in CLI mode"""
    app = None
    try:
        # Create a headless app instance (no GUI initialization)
        app = HeadlessApp()
        
        # Validate and set the whisper model
        if args.model:
            try:
                model_ref = _model_ref(args.model)
                model = app.inference_backend.get_model(model_ref)
            except ValueError as error:
                print(f"Error: {error}")
                return 1
            if "transcription" not in model.capabilities:
                print(f"Error: Model '{model_ref}' cannot transcribe.")
                return 1
            args.model = str(model_ref)
        else:
            # Use default model
            default_model = str(ModelRef(LOCAL_WHISPER_BACKEND, 'precise'))
            if default_model in app.transcription_models:
                args.model = default_model
            elif app.transcription_models:
                args.model = next(iter(app.transcription_models))
            else:
                print("Error: No Whisper models found.")
                return 1
        
        # Create job from CLI arguments
        job = create_job_from_cli_args(args)
        job.diarization_model = select_diarization_model(
            app.inference_backend, job.transcription_model, job.num_speakers
        )
        
        # Validate files
        if not os.path.exists(job.audio_file):
            print(f"Error: Audio file '{job.audio_file}' not found.")
            return 1
        
        # Check output directory exists
        output_dir = os.path.dirname(os.path.abspath(job.transcript_file))
        if not os.path.exists(output_dir):
            try:
                os.makedirs(output_dir)
            except Exception as e:
                print(f"Error: Cannot create output directory '{output_dir}': {e}")
                return 1
        
        # Add the job to the queue
        app.queue.add_job(job)
        
        print(f"Starting transcription of '{job.audio_file}'...")
        print(f"Output will be saved to '{job.transcript_file}'")
        print(f"Language: {_job_language_name(job)}")
        print(f"Model: {args.model}")
        print(f"Speaker detection: {_job_speaker_setting(job)}")
        print()
        
        # Start transcription worker with the queue
        app.transcription_worker()
        
        # Check results
        final_summary = app.queue.get_queue_summary()
        if final_summary['finished'] > 0:
            print(f"\nTranscription completed successfully!")
            print(f"Output saved to: {job.transcript_file}")
            return 0
        else:
            if final_summary.get('canceled', 0) > 0:
                print(f"\nTranscription canceled by user.")
                return 1
            print(f"\nTranscription failed!")
            failed_jobs = app.queue.get_failed_jobs()
            if failed_jobs:
                print(f"Error: {failed_jobs[0].error_message}")
            return 1
            
    except Exception as e:
        print(f"Error: {str(e)}")
        return 1
    finally:
        if app is not None:
            _cleanup_app(app)

def show_available_models():
    """Show available Whisper models"""
    app = None
    try:
        # Create headless app instance to get models
        app = HeadlessApp()
        models = app.inference_backend.list_models("transcription")
        
        print("Available Whisper models:")
        for model in models:
            print(f"  - {model.ref} ({model.display_name})")
        
        if not models:
            print("  No models found. Please check your installation.")
    except Exception as e:
        print(f"Error getting models: {str(e)}")
    finally:
        if app is not None:
            _cleanup_app(app)

def noScribeMain():
    """
    Main entry point for the noScribe app.
    """

    # Get desired locale from the user as defined in the config file or use
    # the system locale.
    app_locale = config.get("locale", "auto")

    if app_locale == "auto":
        try:
            app_locale = locale.getlocale()[0][0:2].lower()
            logger.debug("Identifying user locale as \"%s\".", app_locale)
        except Exception as e:
            logger.exception(e)
            logger.warning(
                "Could not determine system locale. "
                "Using \"en\" as fallback."
            )
            # If anything goes wrong, use English as the default setting.
            app_locale = "en"

        config["locale"] = app_locale

    # This is necessary due to the use of python-i18n. It does not work very
    # well with pyinstaller and the use of `importlib.resources` but which is
    # necessary if using an own noScribe module directory. i18n will fail every
    # time it can't find a string in an unsupported language if the directory
    # from `i18n.load_path.append()` is not avaible anymore (which is the case
    # for `importlib.resources` files). Thus, we need to check whether the
    # current locale is a supported one in i18n translation files.
    #
    # TODO: switch to getttext soon (see below).
    if app_locale not in suppported_locales:
        logger.warning(
            "Unsupported system locale \"%s\". Using \"en\" as fallback.",
            app_locale
        )
        app_locale = "en"
        config["locale"] = app_locale

    # Localisation settings
    #
    # See: https://pypi.org/project/python-i18n/
    #
    # TODO: python-i18n is unmaintaind for 6 years now. Replace it with the gettext
    # implementation from the python standard library.
    #
    # Using memoization (keeps all translations in memory instead of loading
    # each translation from file). This should make things faster and increased
    # memory usage should be negligible (in the case of a ML app). i18n still
    # reads the load path again for keys it has not memoized yet (a missing
    # key, or the fallback to "en"), so the path must stay valid for the whole
    # run; see `utils.translations_dir()`.
    i18n.set("filename_format", "{locale}.{format}")
    i18n.set("enable_memoization", True)
    i18n.set("fallback", "en")
    i18n.set("locale", app_locale)

    try:
        i18n.load_path.append(utils.translations_dir())
        print("\nnoScribe")
        print(t("app_header"), "\n")
    except Exception as e:
        logger.error(
            "Failed to load localization files. "
            "noScribe cannot start without them and needs to close."
        )
        _show_startup_error(
            "noScribe could not load localization files and needs to close."
        )
        raise exception.LocalizationLoadingError from e

    # Parse command line arguments
    args = parse_cli_args()

    # Handle special case: show available models
    if args.help_models:
        show_available_models()
        sys.exit(0)

    # If explicit headless requested, run pure CLI mode
    if getattr(args, 'no_gui', False):
        if args.audio_file and args.output_file:
            exit_code = run_cli_mode(args)
            sys.exit(exit_code)
        else:
            print("Error: --no-gui requires both audio_file and output_file.")
            print("Usage: python -m noScribe <audio_file> <output_file> [options] --no-gui")
            sys.exit(1)

    # Default: show GUI, even with CLI args
    app = App()

    # If arguments were provided, prefill and optionally auto-start
    try:
        # Prefill selected model if provided
        desired_model_name = None
        if getattr(args, 'model', None):
            try:
                model_ref = str(_model_ref(args.model))
            except ValueError:
                model_ref = None
            if model_ref in app.transcription_models:
                desired_model_name = app.transcription_model_labels[model_ref]
            else:
                app.logn(f"Warning: Model '{args.model}' not found. Using default GUI selection.")

        if desired_model_name:
            try:
                app.option_menu_whisper_model.set(desired_model_name)
            except Exception:
                pass

        # Prefill files if provided
        if getattr(args, 'audio_file', None):
            app.audio_files_list = [args.audio_file]
            try:
                app.button_audio_file_name.configure(text=os.path.basename(args.audio_file))
            except Exception:
                pass
            app.logn()
            app.logn(t('log_audio_file_selected') + f'\n{args.audio_file}')

        if getattr(args, 'output_file', None):
            app.transcript_files_list = [args.output_file]
            try:
                app.button_transcript_file_name.configure(text=os.path.basename(args.output_file))
            except Exception:
                pass
            app.logn()
            app.logn(t('log_transcript_filename') + f'\n{args.output_file}')

        # Prefill other options if provided
        if getattr(args, 'start', None):
            app.entry_start.delete(0, 'end')
            app.entry_start.insert(0, args.start)
        if getattr(args, 'stop', None):
            app.entry_stop.delete(0, 'end')
            app.entry_stop.insert(0, args.stop)
        if getattr(args, 'language', None):
            app.option_menu_language.set(args.language)
        if getattr(args, 'pause', None):
            app.option_menu_pause.set(args.pause)
        if getattr(args, 'speaker_detection', None):
            app.option_menu_speaker.set(args.speaker_detection)
        if getattr(args, 'speaker_names', None) is not None:
            app.entry_speaker_names.delete(0, 'end')
            app.entry_speaker_names.insert(0, args.speaker_names)
        # .set() above does not fire the dropdown's command, so sync the
        # names field's visibility to whatever the options now say.
        app._on_speaker_detection_changed()
        if getattr(args, 'overlapping', None) is not None:
            if args.overlapping:
                app.check_box_overlapping.select()
            else:
                app.check_box_overlapping.deselect()
        if getattr(args, 'disfluencies', None) is not None:
            if args.disfluencies:
                app.check_box_disfluencies.select()
            else:
                app.check_box_disfluencies.deselect()
        if getattr(args, 'timestamps', None) is not None:
            if args.timestamps:
                app.check_box_timestamps.select()
            else:
                app.check_box_timestamps.deselect()

        # If both files provided, create a job and auto-start in GUI
        if len(app.audio_files_list) > 0 and len(app.transcript_files_list) > 0:
            # Start the job
            app.create_job()

    except Exception as e:
        # Non-fatal: continue to show GUI
        print(f"Warning: Failed to prefill GUI from CLI args: {e}")

    # Enter GUI main loop
    app.mainloop()

if __name__ == "__main__":
    noScribeMain()
