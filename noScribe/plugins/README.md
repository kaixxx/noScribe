# noScribe backend plugins

This document is the implementation guide for contributors and coding agents
that add or change an inference backend. Read it together with `manifest.py`,
`registry.py`, and `protocol.py` before modifying a plugin.

## Directory layout

Shared infrastructure lives directly in this package. Each backend has its own
importable subpackage:

```text
plugins/
├── factory.py
├── manifest.py
├── protocol.py
├── registry.py
├── local_asr.py
├── local_crispasr/
│   ├── __init__.py
│   ├── plugin.py
│   ├── settings.py
│   ├── models.py
│   ├── worker.py
│   ├── runtime.py
│   ├── boundaries.py
│   └── backend.json
├── local_faster_whisper/
│   ├── __init__.py
│   ├── plugin.py
│   ├── settings.py
│   ├── models.py
│   ├── worker.py
│   └── backend.json
├── local_nemotron/
│   ├── backend.json
│   ├── plugin.py
│   ├── settings.py
│   ├── worker.py
│   ├── segmentation.py
│   └── model/
└── local_pyannote/
    ├── backend.json
    ├── plugin.py
    ├── settings.py
    ├── worker.py
    └── model/
```

Python package names use underscores. Public backend IDs use hyphens. For
example, package `local_crispasr` declares backend ID `local-crispasr`.

Future downloaded plugins will live outside the source tree in the user's
noScribe configuration directory. Their manifests use the same format, but
their discovery and signature verification belong to the future plugin
manager, not to `BackendRegistry`.

## Per-plugin installation settings

The desktop reads `<noScribe user configuration>/plugin-settings/<backend-id>.yml`.
The server reads its own `plugin_settings_dir`; by default this is
`plugin-settings/` beside the server YAML file. These are installation settings,
never client-controlled job options. Plugin packages and their defaults remain
separate from writable settings so updates need not overwrite user choices.

`PluginSettingsStore` supplies `path_for()`, `load()` and atomic `save()` without
knowing any plugin-specific fields. Each plugin defines and validates its own
settings class (see `local_crispasr/settings.py` and `local_nemotron/settings.py`).
An independently installed plugin can use the same store with its own manifest
ID; adding settings does not require adding fields to the central app config.
IDs used as settings filenames must start with an ASCII letter or digit and
contain only ASCII letters, digits, dots, underscores or hyphens.

For example, `local-crispasr.yml`:

```yaml
device: cpu
cpu_threads: 8
vad_threshold: 0.5
mark_chunk_boundaries: false
```

Set `mark_chunk_boundaries: true` to append a diagnostic `|` to the last
segment of each committed CrispASR audio window, including the final window.
It defaults to `false` and applies to desktop and server installations.
Restart the application or server after editing the plugin settings.

And `local-nemotron.yml`:

```yaml
device: cuda
```

For custom CTranslate2 models, configure `local-faster-whisper.yml` separately:

```yaml
device: auto
cpu_threads: 4
vad_threshold: 0.5
```

CrispASR accepts `auto`, `cpu`, `cuda`, `metal` and `vulkan`.
faster-whisper accepts `auto`, `cpu` and `cuda`; CrispASR-only options such as
`mark_chunk_boundaries` are not accepted by its settings schema.
Nemotron accepts `auto`, `cpu`, `cuda` and `mps`.
`auto` retains automatic device selection and permits one CPU retry for a
classified GPU failure or a native worker crash after a GPU was selected.
Desktop and server retries apply only to the current task, without prompts or
changes to plugin settings. The next job tries the configured hardware again.
Explicit devices are passed through without automatic fallback; an unavailable
explicit device produces a worker error.

On the server, absent files or fields use the plugin's own defaults; central
server configuration contains no worker options. Desktop migration transfers
released central worker settings into the plugin files once, as described below.
Afterward, worker settings come exclusively from their plugin files and defaults.
Settings are loaded on startup;
restart after editing. Invalid files
or unsupported settings fail explicitly. Settings are not included in model
catalogues or sent with remote jobs.

### Migrating desktop settings from version 0.8

Before normal startup saves any settings, the desktop backs up the exact original
bytes of `config.yml` to `config.yml.pre-plugin-migration.bak`. An existing
different backup is retained and a numbered backup is created instead. It then
creates or completes these files under the user's `plugin-settings/` directory:

| Central setting | Destination |
|---|---|
| `threads` | `cpu_threads` in both ASR plugins |
| `voice_activity_detection_threshold` | `vad_threshold` in both ASR plugins |
| `force_whisper_cpu` | `device: cpu` or `auto` in both ASR plugins |
| `force_pyannote_cpu` (also accepts `pyannote_force_cpu`) | `device` in Pyannote and Nemotron |
| `force_nemotron_cpu`, if explicitly set | Nemotron's `device`, taking precedence over the inherited Pyannote choice |

Existing plugin fields take precedence; remaining fields use migrated values or
the plugin's defaults. Values are validated before any file is changed. The
three obsolete settings `whisper_compute_type`, `whisper_beam_size` and
`whisper_temperature` are discarded. The moved worker keys are also removed
from the central config. General settings, including language, transcript
formatting and `worker_idle_timeout_seconds`, stay central. Separate Silero
pause detection reads `local-crispasr.yml`'s `vad_threshold`.

Plugin files and the central config are replaced atomically. The central
`settings_schema_version: 1` marker is committed only after all plugin files
have been written. If a write fails, startup stops and the central file remains
unchanged. A subsequent startup resumes migration, retaining already written
plugin values and reusing a matching backup. A new installation gets plugin
defaults without an original-file backup. No models or plugins are installed.

If an older noScribe version later reintroduces central worker defaults, the
desktop removes these obsolete keys on every load. Once migration is marked
complete, these values are never imported again: plugin files and the original
backup remain untouched, and missing plugin files use plugin defaults. General
settings changed by the older version are retained. Cleanup is atomic and does
not create additional migration backups. Configurations with a future schema
version are left untouched by this cleanup.

The server does not run this desktop migration. Its settings remain exclusively
administrator-managed.

The two ASR plugins replace the development-only `local-whisper` plugin.
Its old IDs are not aliased and `local-whisper.yml` settings are not migrated.
The desktop config loader separately normalizes saved selections of the three
standard ASR models; it preserves custom and remote model references.
Desktop and server must be updated together. Model files remain in their
existing directories and are assigned by format. `local_asr.py` shares small
adapter helpers; `inference.py` and `worker_channel.py` share process control.
CrispASR model configuration, chunking, alignment and CUDA session recovery
belong exclusively to `local_crispasr`; CTranslate2 decoding belongs exclusively
to `local_faster_whisper`.

This supplies settings storage and initialization for plugins, not an installer
or automatic loading of arbitrary downloaded code. External worker discovery,
packaging, installation, updates and verification remain future plugin-manager
work; bundled plugins continue to be constructed by `factory.py`.

## Diarization models

The built-in registry ships Nemotron. Its adapter, worker, settings and offline
checkpoint live under `local_nemotron/`. For a source checkout, use `git lfs pull`
to materialize the model before running a transcription or building a package.
The worker uses the model files next to it.

Pyannote's adapter, worker and model files remain under `local_pyannote/`.
An explicitly selected Pyannote backend can receive a requested number of
speakers and uses the existing interval assignment. The built-in registry
does not register it. The desktop setting `diarization_engine: pyannote`
can select it when the chosen server already offers it.

## Remote backend profiles

Remote server connections are configured independently from `config.yml`.
Put one YAML file per connection into the `backends/` directory below the
noScribe user configuration directory:

```text
backends/
|-- ifs-server.yml
`-- test-server.yml
```

Each file uses the versioned remote-profile schema:

```yaml
schema_version: 1
id: ifs-server
name: IfS-Server
driver: noscribe-http-v1
enabled: true
compression: false
url: https://api.institut.example/noscribe
api_key: secret
```

The `id` is the stable internal backend ID and must be unique across all
profiles. The `name` is shown in the GUI after every model offered by this
profile. URLs must use HTTPS and must not contain credentials; plain HTTP is
accepted only for loopback development servers and literal IPv4 addresses in
the private RFC 1918 ranges. Hostnames, public addresses, and other reserved
address ranges still require HTTPS. API keys are currently stored as plain
text, so profile files must be protected like other credentials.

The URL points to the native service base. For a worker running on the same
machine, use `http://127.0.0.1:8766/noscribe`. The desktop app adds `/models`
and `/jobs` to that base. To migrate an existing profile, append `/noscribe`
to its old host URL, for example
`https://api.institut.example` becomes `https://api.institut.example/noscribe`.
If the URL already ends in `/v1`, replace that suffix with `/noscribe`.
Edit the URL in the server manager or in the profile's YAML file, then use
**Test connection**. Keep the existing profile ID, driver, and API key.

The desktop GUI exposes these files through **Add or manage server...** at the
end of the model menu. It can create, edit, enable, test, and delete profiles.
The **Speed up audio uploads** checkbox stores `compression: true` in the profile and
selects mono Opus at 48 kbit/s when the server advertises `opus_upload`.
FLAC is the default and is used when the server omits `opus_upload`.
Changes are synchronized with the backend registry immediately; profile
changes are blocked while an inference backend is active.

`remote_profiles.py` creates the directory and loads both `.yml` and `.yaml`
files. Invalid files are reported individually and do not prevent other
profiles from loading. A valid profile configures a connection; the driver is
still responsible for obtaining the server's model catalogue and creating a
remote plugin for the registry.

## Responsibilities

- `manifest.py` parses and validates versioned `backend.json` files.
- `protocol.py` owns the transport-neutral request and event envelopes.
- `registry.py` stores plugins, publishes their model catalogue, routes a
  request by `ModelRef.backend_id`, and forwards cancellation.
- `factory.py` constructs only the plugins shipped with noScribe. Plugin
  behavior must not be implemented there.
- A plugin's `plugin.py` adapts its worker or remote driver to the registry
  interface and returns `ModelDescriptor` objects.
- Hardware and dependency details stay inside the providing backend. They are
  not job parameters and must not leak into the GUI.

The GUI must build model choices from `BackendRegistry.model_options()`. It
must not contain a hard-coded list of backend IDs or model IDs. Qualified
model references remain the stored and internal values. Presentation labels
hide local backend names unless two local models have the same display name;
remote models always include the remote profile name in parentheses.

Backend plugins are addressed by the backend part of a qualified model
reference such as `local-crispasr:precise`. Every plugin has a versioned
`backend.json` manifest and advertises its models at runtime.
The optional manifest-level `engine` describes single-engine plugins; a remote
or external plugin may instead advertise models from several engines.

## Execution types

- `builtin`: adapter code and dependencies are part of the noScribe build.
- `external`: an independently packaged worker executable. The manifest's
  `command` is resolved relative to the installed plugin directory.
- `remote`: a configuration package using a driver bundled with noScribe.
  The bundled `noscribe-http-v1` driver is implemented in `remote_http/`.

CrispASR, faster-whisper and Nemotron use `builtin`, so they share the
same PyInstaller runtime and dependencies. The execution type is packaging
metadata; all plugins are exposed through the same registry interface.

## noScribe HTTP protocol version 3

The bundled remote driver authenticates every request with
`Authorization: Bearer <API_KEY>`. On startup it requests `GET /noscribe/models`.
The response identifies the protocol and advertises model capabilities:

```json
{
  "protocol_version": 3,
  "server_version": "0.1.0",
  "features": ["queued_workflows", "opus_upload"],
  "data": [
    {
      "id": "local-crispasr/precise",
      "name": "precise",
      "engine": "cohere_v2",
      "capabilities": ["transcription"]
    }
  ]
}
```

The driver checks for protocol version 3 and `queued_workflows` during model
discovery. `POST /noscribe/jobs` reserves one transcription task, one diarization
task, or both. The client polls `GET /noscribe/jobs/{job_id}` with the
`X-noScribe-Job-Token` header. Once the job reaches `ready_for_upload`, the
client sends the raw FLAC or Ogg Opus body to
`POST /noscribe/jobs/{job_id}/audio` with the same token. A combined workflow
uploads its recording once.

The response is an `application/x-ndjson` stream. Worker events include a
`task_index` and `operation`; every task ends with `task_result`, and the whole
workflow ends with one `result` event. The remote driver forwards transcription
segments and completed diarization results through typed callbacks as they
arrive, so the desktop can use the same live display path as local workers.
Send `DELETE /noscribe/jobs/{job_id}` with the job token to cancel.

Before upload, the desktop pipeline extracts the selected recording range
and converts it to 16 kHz mono FLAC or to mono Ogg Opus when enabled and
supported. The desktop uses Nemotron on the selected server when offered.
Otherwise, it runs the bundled Nemotron locally. Pyannote requires explicit
selection and availability.

### Development dummy server

The repository includes a dependency-free dummy server for testing queued
workflows without inference models or a GPU:

```powershell
conda run -n noScribe_0_6_non_cuda python tools/noscribe_dummy_server.py
```

The server listens only on `127.0.0.1:8765` by default and prints a complete
profile on startup. Save that profile as, for example,
`backends/dummy-server.yml` below the noScribe user configuration directory,
then restart noScribe. The model menu will contain
`Dummy transcription (Dummy-Server)`. The server accepts the generated FLAC
upload in memory, streams fixed transcription and diarization events, and
does not write uploaded data to disk. Stop it with Ctrl+C.

Useful options are `--port`, `--token`, and `--delay`. The dummy server uses
plain HTTP deliberately and is intended only for loopback development.

## External worker protocol version 1

External workers will use JSON Lines over standard input and output. A request
has this envelope:

```json
{"protocol_version":1,"id":"job-1","method":"transcribe","params":{}}
```

Supported methods are `transcribe`, `diarize`, `cancel`, and `health`. Workers
respond with the event shapes already used by the built-in multiprocessing
workers: `log`, `status`, `progress`, `segment`, and `result`. A `result` event
always contains an `ok` flag. Only one inference request is active per worker;
therefore the current event envelope does not need to repeat the request ID.

A diarization worker reports the progress of the full task as
`{"type":"progress","step":"diarization","pct":0}`. Each worker calculates
its own percentage, from 0 to 100. It reports 100 after preparing a successful
result. The server forwards the same percentage to the client.

Manifest and protocol versions are checked before a plugin is registered.
Downloading, signature verification, and discovery of an installed-plugin
directory will be added with the plugin manager; they are deliberately not
part of the registry itself.

## Adding a bundled plugin

1. Create an importable directory such as `local_voxtral/`.
2. Add `__init__.py`, `plugin.py`, and `backend.json`.
3. Give the manifest a unique, stable backend ID without a colon.
4. Implement `list_models()`, `cancel()`, and `close()`. Implement
   `transcribe()` and/or `diarize()` according to the advertised capabilities.
5. Return qualified `ModelRef` values whose backend ID equals the manifest ID.
6. Add construction to `factory.py`; do not add backend-specific branches to
   the GUI or registry.
7. Use message IDs plus structured parameters for user-facing status. Do not
   translate messages in a worker.
8. Keep worker imports light. Windows and macOS multiprocessing use `spawn`, so
   heavy libraries must be imported inside the worker entry point.
9. Add manifest, catalogue, routing, cancellation, and error tests.
10. Run the complete test suite and verify all PyInstaller specs.

All PyInstaller specs collect `**/backend.json` from `noScribe.plugins`
automatically. A plugin with additional data or native libraries still needs
explicit packaging rules.

## Compatibility rules

### Extensible requests and results

`TranscriptionRequest` and `DiarizationRequest` have an optional `extensions`
JSON object. Transcription words, segments and info, and diarization segments
and results can also carry `extensions`. Use an identifying key (for example
your plugin ID) to avoid collisions. The plugin owns the contents; no central
schema or per-extension version is required. Consumers that interpret an
extension must agree with its producer on its meaning. Unknown result data
must survive adapter conversions even when consumers ignore it.

`diarize()` returns `DiarizationResult(segments, extensions)`. It supports
iteration and indexing for segment-only consumers. `None` means no diarization
was performed; an empty result means it ran and found no segments. Desktop and
server workflows pass the complete result as `TranscriptionRequest.diarization`
to subsequent transcription. Workers may ignore this context. The built-in
local ASR adapter forwards it without changing ASR inference.

All timestamps refer to the supplied audio excerpt, without the desktop's
transcript offset. Diarization uses milliseconds internally and in local worker
messages, seconds on HTTP. Extension contents are never converted implicitly:
plugins must document their units and speaker-label correspondence. Transport
data, not server-local paths or Python/NumPy objects; use JSON-compatible values.

Queued HTTP tasks carry request extensions and optional externally computed
diarization under `options`. A preceding server diarization takes precedence
over supplied context. Diarization `task_result` events carry `extensions`
beside `segments`. Existing HTTP reservation size limits still apply; this
does not implement a separate large-array download protocol. Legacy servers
without queued workflows reject extended requests in the adapter explicitly.

- Increment the protocol version only for an incompatible wire-format change.
- Treat backend IDs and model IDs as persistent identifiers once released.
- Add capabilities rather than testing concrete backend names in consumers.
- Word-level timestamps are optional result data even when requested by a
  backend; consumers must continue to handle an empty word list.
- A plugin must reject unsupported operations or options explicitly rather
  than silently routing them to another backend.
