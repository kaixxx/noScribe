# noScribe inference server

Version 3 of the native HTTP API uses the `/noscribe` namespace. Update the
server, reverse proxy, and desktop client together when migrating from version 2.

The server reuses the same `local-crispasr`, `local-faster-whisper` and `local-nemotron` plugins as the
desktop application. It accepts atomic workflows containing transcription,
diarization, or both. A single execution slot serializes all workflows on CPU
and GPU alike.

## Trust boundary

The worker has no users, API keys, quotas, or result store. It must listen only
on `127.0.0.1` or `::1`. An authenticated reverse proxy is the only public
service and forwards accepted requests to the worker. The bearer token in a
desktop remote profile is meant for that proxy; the worker deliberately
ignores it.

Job IDs do not grant access. Every reservation returns a random 256-bit
capability token, sent only in the `X-noScribe-Job-Token` header. It authorizes
status, upload, and cancellation for that job and disappears shortly after the
job finishes.

## Installation and startup

The HTTP server dependencies are included in noScribe's normal platform
requirements. Install the appropriate requirements file for the host. For a
Linux server:

```bash
python -m pip install -r environments/requirements_linux.txt
cp noscribe-server.example.yml /etc/noscribe/server.yml
python -m noScribe.server --config /etc/noscribe/server.yml
```

The source installation runs the server directly from the checkout.
PyInstaller desktop bundles omit the server. You can update a centrally
managed server independently of rebuilding the desktop application.

On Windows, use `requirements_win_cuda.txt` or `requirements_win_cpu.txt`
instead. No separate server requirements installation is needed.

Fetch the bundled Nemotron checkpoint with `git lfs pull` when preparing the source checkout. The server loads it from the plugin directory offline.

Run `python -m noScribe.asr_assets` to install the verified Cohere and Silero files.
The historical `whisper_models_dir` accepts CrispASR GGUF and Whisper GGML files as well as [local faster-whisper directories](../../docs/crispasr.md#custom-faster-whisper-models). Worker settings belong to the server administrator and are
not taken from the desktop configuration or remote job options.

CrispASR model files are advertised under `local-crispasr/<model>`;
complete CTranslate2 model directories under `local-faster-whisper/<model>`.
Each ASR plugin has its own settings file. The previous development-only
`local-whisper` IDs and settings file are not supported; update the desktop
and server together and use the new plugin defaults or configure new files.

We recommend also installing **more languages (Whisper)** (Whisper large-v3-turbo)
so users can transcribe languages outside the Cohere models' language set.
An administrator should install it before offering the server to users.
From the source checkout, using the server's Python environment, run:

```bash
python -c "from noScribe.asr_assets import ROOT, WHISPER, WHISPER_MODEL_ID; print(WHISPER.install(ROOT / WHISPER_MODEL_ID))"
```

This explicitly downloads the pinned model into
`models/Whisper - more languages/` and verifies its SHA-256 checksum. If
`whisper_models_dir` points elsewhere, place the verified model subdirectory
in that configured directory. For an offline server, run the download on a
connected preparation machine and transfer the verified subdirectory.
Restart the server afterward; the model is advertised as
`local-crispasr/Whisper - more languages` and runs through CrispASR.
Neither server startup nor a frontend model selection downloads missing models.

Each plugin reads its own YAML file from `plugin_settings_dir`, defaulting to
`plugin-settings/` beside the server configuration. Relative paths for this
setting are resolved against the server configuration file, not the working
directory. For example:

```yaml
# plugin-settings/local-crispasr.yml
device: cpu
cpu_threads: 8
vad_threshold: 0.5
```

Use a separate `plugin-settings/local-faster-whisper.yml` for CTranslate2
models, with `device: auto` (or `cpu`/`cuda`), `cpu_threads: 4` and
`vad_threshold: 0.5` as its defaults. Its settings do not affect CrispASR.

```yaml
# plugin-settings/local-nemotron.yml
device: cuda
```

`device: auto` selects the available hardware and retries a failed GPU task
once on the server's CPU. This applies only to classified GPU errors and
worker crashes after a GPU was selected. It never changes saved settings:
the next task or job tries the configured hardware again. An explicit `cuda`
setting fails if unusable; `cpu` always uses the CPU. No retry prompts are shown.

Worker options are configured exclusively in the corresponding plugin file.
Missing files or fields use that plugin's own defaults. Central worker options
such as `force_cpu`, `cpu_threads` and `vad_threshold` are not accepted in the
server configuration. Restart after editing settings.
See the [plugin guide](../plugins/README.md) for schema ownership and
the distinction between configuration and plugin installation.

## Docker on Linux

The CUDA server build targets Linux/amd64 and uses the repository root as its
build context.

```bash
git lfs pull
docker build --platform linux/amd64 -f docker/Dockerfile --target server \
  --build-arg TORCH_VARIANT=cu128 -t noscribe-server:0.8.0-r1-cuda .
```

Use the noScribe source version and a new build revision for each image you
intend to retain. The CUDA Python package set is pinned in
`docker/requirements-cu128.lock`, with the additional HTTP dependencies pinned in
`docker/requirements-server.lock`. The latter also needs checking when updating
the CUDA lock or the server dependencies. For GPU access, the host
needs an NVIDIA driver for the RTX 5090 and CUDA 12.8 plus the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
On the RTX 5090, use `local-crispasr/precise` for the first GPU smoke test.

The image includes both Cohere variants under `/opt/noscribe/models`
(`precise/` and `fast/`). The build downloads them at fixed revisions and
verifies each GGUF by SHA-256. It also checks the bundled Nemotron
checkpoint at `/opt/noscribe/noScribe/plugins/local_nemotron/model`. If the
checkout contains an LFS pointer, the build fails and asks you to run
`git lfs pull`. Both plugins load from disk at runtime.

more languages (Whisper) is not included in the standard image. We recommend
provisioning it as described above in an administrator-managed model directory
and mounting that directory read-only using `whisper_models_dir`. Include the
`fast/` and `precise/` subdirectories there as well to retain both Cohere models.

Keep a separate configuration directory per image tag in the deployment
directory.

```bash
release=0.8.0-r1-cuda
mkdir -p "./releases/$release/plugin-settings"
cp /path/to/noScribe/noscribe-server.example.yml "./releases/$release/server.yml"
```

Set these values in that `server.yml`. Keep the other limits from the example
or adapt them to the host and proxy.

```yaml
host: 127.0.0.1
port: 8766
whisper_models_dir: /opt/noscribe/models
plugin_settings_dir: plugin-settings
runtime_dir: /run/noscribe-server
require_tmpfs: true
log_file: /var/log/noscribe/noscribe-server.log
```

The image runs `python -m noScribe.server --config /etc/noscribe/server.yml` as
UID/GID 1000. The whole configuration directory is mounted read-only so the two
plugin YAML files remain alongside `server.yml`. Make the directories
traversable and the files readable by UID 1000. To require GPU inference, set
`device: cuda` in both `plugin-settings/local-crispasr.yml` and
`plugin-settings/local-nemotron.yml`. For additional ASR models, mount a
directory of complete model subdirectories read-only and set
`whisper_models_dir` to its absolute container path. This replaces the configured
model list, so include any built-in variants you still want available.

### Reverse proxy on the host

Save this as `compose.yml`. The `gpus` setting requires Docker Compose 2.30 or
later.

```yaml
services:
  noscribe:
    image: "noscribe-server:${NOSCRIBE_RELEASE:?set NOSCRIBE_RELEASE}"
    network_mode: host
    gpus: all
    volumes:
      - "./releases/${NOSCRIBE_RELEASE}:/etc/noscribe:ro"
      - "noscribe-logs:/var/log/noscribe"
    tmpfs:
      - "/run/noscribe-server:rw,noexec,nosuid,nodev,size=4g,mode=0700,uid=1000,gid=1000"

volumes:
  noscribe-logs:
```

```bash
export NOSCRIBE_RELEASE=0.8.0-r1-cuda
docker compose up -d --no-build
curl -fsS http://127.0.0.1:8766/noscribe/health
curl -fsS http://127.0.0.1:8766/noscribe/models
```

On Linux, host networking lets the host's authenticated HTTPS proxy reach the
worker at `http://127.0.0.1:8766`. The worker enforces loopback binding. Publish
only the HTTPS proxy to the network. The private 4 GiB tmpfs accommodates the
default 1 GiB FLAC upload plus its decoded 24-hour mono WAV at 16 kHz and 16 bits.
Adjust the tmpfs size if you increase the upload or duration limits.

### Reverse proxy in Compose

The `compose.proxy.yml` override puts the worker in the proxy's network namespace.

```yaml
services:
  noscribe:
    network_mode: "service:proxy"
  proxy:
    image: "${NOSCRIBE_PROXY_IMAGE:?set NOSCRIBE_PROXY_IMAGE}"
    ports:
      - "443:443"
    volumes:
      - "./proxy/conf.d:/etc/nginx/conf.d:ro"
      - "./proxy/tls:/etc/nginx/tls:ro"
```

Set `NOSCRIBE_PROXY_IMAGE` to your versioned Nginx image with
`auth_request` support. Prepare the HTTPS site, TLS files and authentication
upstream using the [reverse-proxy example](../../deploy/nginx/noscribe.conf.example).
Point the authentication subrequest to your actual gateway. Keep `/noscribe/health`
internal or apply the same authentication to it before exposing it. Set the
noScribe upstream to `http://127.0.0.1:8766` and publish only proxy port 443.
For a direct worker health check in this layout, run the request from inside
either container.

```bash
docker compose -f compose.yml -f compose.proxy.yml up -d --no-build
```

### Rolling back

Retain the previous image and its complete `releases/<tag>/` directory,
including the plugin YAML files. Wait for active jobs to finish before
switching `NOSCRIBE_RELEASE` and recreating the worker.

```bash
export NOSCRIBE_RELEASE=0.8.0-r1-cuda  # use the tag you previously deployed
docker compose up -d --no-build --force-recreate noscribe
```

For the shared namespace layout, recreate the worker with both Compose files.

```bash
docker compose -f compose.yml -f compose.proxy.yml up -d --no-build --force-recreate noscribe
```

If the proxy is also being replaced, recreate both services together so the
worker joins the new proxy namespace. After the switch, check the deployed
version's health and model discovery endpoints. For this version, use
`/noscribe/health` and `/noscribe/models`.

## Queue and upload protocol

Check worker availability with `GET /noscribe/health`. Discover the models, their
capabilities, and feature flags with `GET /noscribe/models`. The desktop client
requires `protocol_version: 3` and the `queued_workflows` flag.

Reserve a job without audio. Use a single entry in `tasks` for transcription
or diarization on its own.

```http
POST /noscribe/jobs
Content-Type: application/json

{
  "tasks": [
    {
      "type": "diarization",
      "model": "local-nemotron/default",
      "options": {}
    },
    {
      "type": "transcription",
      "model": "local-crispasr/precise",
      "options": {"language": "de"}
    }
  ],
  "audio": {"filename": "interview.flac", "size": 12345678}
}
```

Nemotron estimates the speaker count automatically, including when a client supplies `num_speakers`.

The response contains `job_id`, `job_token`, `state`, and `position`. Poll
`GET /noscribe/jobs/{job_id}` with the token in `X-noScribe-Job-Token`. Once
the state is `ready_for_upload`, send the audio bytes as the raw request body.
Use the `.flac` filename extension and `audio/flac` for 16 kHz mono FLAC.
For Ogg Opus, use `.opus` and
`audio/ogg`. Opus support is advertised as `opus_upload` by `/noscribe/models`.

Reservation JSON is limited to 64 KiB and one workflow contains at most two
tasks (one diarization and one transcription request).

```http
POST /noscribe/jobs/{job_id}/audio
X-noScribe-Job-Token: <job_token>
Content-Type: audio/flac
Content-Length: 12345678
```

The NDJSON response contains progress and segment events, one `task_result`
per operation, and a final `result`. There is no endpoint for downloading a
previous result.

A CPU retry starts the same task again with a `task_started` event containing
`retry: true`. Clients must discard the earlier segments of that task before
consuming its replacement output. Cancel with `DELETE /noscribe/jobs/{job_id}`
and the same job token. Uploading or running jobs enter `cancelling` and keep
their execution slot until cleanup finishes.

At most 50 reservations wait by default. A ready client has 30 seconds to
begin its upload. Queued reservations must keep polling and expire when
abandoned. Audio is not accepted while a reservation waits.

The server administrator controls three independent deadlines in
`server.yml`:

- `job_timeout_seconds` (86400 by default) bounds the complete processing job.
- `worker_idle_timeout_seconds` (900) bounds the time without a message from
  the local inference subprocess. A timeout reports the last device and stage,
  terminates the child and escalates to a hard kill if needed.
- `client_idle_timeout_seconds` (120) bounds stalled uploads and result
  delivery to a client that stops consuming events. When the server advertises
  the `client_lease` feature, compatible clients send
  `X-noScribe-Client-Lease: 1` on the audio upload and renew the lease via
  the authenticated job status GET every 15 seconds during processing
  (or more frequently for shorter configured deadlines).
  The server cancels the job if the lease expires.

Native NDJSON streams include empty keepalive lines every five seconds when
idle. Clients skip empty lines. The reverse proxy should forward streaming
responses without buffering. Older clients can still use the API without
the explicit lease. The job and subprocess deadlines also apply to OpenAI
compatible requests, whose disconnect is monitored separately.

## OpenAI-compatible transcription

Use `POST /v1/audio/transcriptions` for one transcription. The native desktop
profile still uses the `/noscribe` base. An OpenAI SDK uses the proxy URL ending
in `/v1` and the institution's API key.

```bash
curl -fsS https://api.institut.example/v1/audio/transcriptions \
  -H "Authorization: Bearer $NOSCRIBE_API_KEY" \
  -F file=@interview.mp3 \
  -F model=whisper-1
```

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://api.institut.example/v1",
    api_key=os.environ["NOSCRIBE_API_KEY"],
)
with open("interview.mp3", "rb") as audio:
    transcript = client.audio.transcriptions.create(model="whisper-1", file=audio)
print(transcript.text)
```

Send a multipart `file` containing WAV, MP3, M4A, FLAC or Ogg Opus audio.
`whisper-1` selects the configured default model. `precise` selects
`local-crispasr/precise`, and qualified transcription model IDs from
`/noscribe/models` are also accepted. Raw HTTP requests may omit `model`.
Pass an optional two-letter language code or `auto` and choose `json`,
`text`, `srt` or `vtt` via `response_format`. The default JSON response contains
only `text`. SRT and VTT contain segment timestamps with no speaker labels.
The endpoint supports one complete response after inference and returns errors
for unsupported options such as diarization, prompts and streaming.

The `openai_transcription` section in
[the example configuration](../../noscribe-server.example.yml) sets the
default model, language, filler-word handling and response format. Set
`language: auto` to detect the language. Set `response_format: srt` or
`response_format: vtt` to return timestamps by default. Choose an installed
transcription model if this server does not offer `local-crispasr/precise`.

The endpoint stages the multipart upload in the runtime directory before
joining the shared job queue. The request remains open while it waits and
runs. A disconnect cancels its job. By default, at most two requests can hold
staged files or execute, each with a 25 MiB audio limit capped by the server's
global upload limit. Queue saturation returns HTTP 429 with `Retry-After`.
Size the runtime tmpfs for staged requests as well as native uploads and a
decoded WAV. If increasing the upload limit, update the exact Nginx location's
body limit to allow multipart overhead.

## Zero-retention controls

Production configuration should use a size-limited tmpfs such as `/run` and
set `require_tmpfs: true`. Uploaded audio and derived WAV files receive random
private names, are deleted in all normal completion and error paths, and stale
files with those generated names are removed at startup. Terminal job metadata
is removed after a short TTL.

The server verifies actual byte count, audio format, declared duration,
upload time, and processing time. It disables process core dumps when launched
through its module entry point. For the zero-retention claim to include memory
pressure, disable swap on the host or use encrypted swap; tmpfs pages can
otherwise be swapped out by Linux.

The operational log excludes request bodies, audio filenames, transcript text,
tokens and raw exception messages. It retains code locations from tracebacks
without source lines or absolute paths. Uvicorn access logging is disabled by
the supplied entry point. Apply the same rule to reverse-proxy and monitoring configuration.
Failed jobs can report diagnostic metadata such as the exception type, worker
stage, and device to the client. Exception messages and server tracebacks are
omitted.

## Operational logging

Starting with `python -m noScribe.server --config server.yml` creates a persistent
JSON-lines log at `logs/noscribe-server.log` beside the configuration file.
Set `log_file` to change this path. Its directory must be writable by the service
account and should be private to administrators. For the supplied systemd unit,
set `log_file: /var/log/noscribe-server/noscribe-server.log`; the unit creates
that private writable directory. For Docker, use the persistent log volume shown
above, separate from the read-only configuration and temporary audio directory.
Existing deployments must provide a writable log location before restarting.

Each line has a UTC timestamp, severity and event name. A random `job_id` links
reservation, queue admission, upload, processing stages, task duration, audio
windows, native recovery/CPU retry, timeout, cancellation, completion and cleanup.
Job metadata includes file type, byte count, audio duration, built-in model ID,
language and supported decoding options. Custom model names are replaced by
`custom`. Worker diagnostics retain exception types, classification, stage,
device and code filenames/line numbers/function names. Hardware memory figures
are captured when workers report them; dependency versions, configured devices,
CPU threads and VAD thresholds are recorded at startup.
Segment text, word contents, arbitrary plugin messages, full paths, source lines,
credentials, IP addresses and request/response bodies are not included.

`log_max_bytes` defaults to 10485760 (10 MiB); `log_backup_count` defaults to 4.
Rotation keeps `noscribe-server.log` and `.1` through `.4`, about 50 MiB total.
These are size limits, not a time-based retention policy. The handler is intended
for the supplied single-process server entry point. Custom ASGI launchers must
call `noScribe.server.audit.configure_logging(config)` once before serving.

User attribution defaults to `unknown`. To enable it, configure the authentication
service to return a stable account identifier in `X-noScribe-User`, use the
supplied proxy settings to overwrite the forwarded header, and set
`log_user_header: X-noScribe-User` in `server.yml`. Use an opaque account ID if
usernames contain sensitive information. Supported IDs contain 1–128 ASCII letters,
digits or `._@+-`; missing or invalid values become `unknown`. The app uses the
identity from job reservation for subsequent processing events. It does not
derive identities from API keys or job tokens. Enable this setting only behind
a proxy that supplies authenticated identities and replaces client values.

For live inspection on PowerShell, run `Get-Content <log_file> -Tail 100 -Wait`.
On Linux, use `tail -f <log_file>`. Filter a job's JSON lines by its `job_id` when
investigating a reported failure.

## Reverse proxy

`deploy/nginx/noscribe.conf.example` shows the relevant transport settings.
Its `auth_request` target is intentionally a placeholder for the institution's
identity/API-key gateway. Authentication, revocation, rate limits, and audit
policy belong there, not in noScribe. Preserve the `/noscribe` prefix when
proxying requests to the worker.

Set the desktop profile URL to the native service base, for example
`https://api.institut.example/noscribe`. For a desktop client on the worker
host, use `http://127.0.0.1:8766/noscribe`. To migrate an existing profile,
append `/noscribe` to the old host URL, or replace a trailing `/v1` with
`/noscribe`. Then use **Test connection** in the desktop server manager.
See the [desktop profile guide](../plugins/README.md#remote-backend-profiles).

The proxy and worker limits should match. Nginx rejects bodies over 1 GiB and
passes request and response streams without disk buffering. Its temporary body
directory should also be on tmpfs as a safeguard. Only the proxy port is
exposed by the firewall.

## GPU coordination

The noScribe scheduler guarantees only that no two noScribe workflows execute
at once. It cannot reserve VRAM against an independent LLM process. Parallel
operation therefore needs measured headroom; exclusive operation needs a
shared coordinator understood by both services. Setting `device: cpu` in each
plugin's settings avoids GPU contention at the cost of throughput.
