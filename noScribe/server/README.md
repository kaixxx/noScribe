# noScribe inference server

Client and server must both support HTTP protocol version 2. Version 1 clients
cannot replace streamed partial transcripts on a CPU retry and must be updated
together with the server. The URL prefix remains `/v1`.

The server reuses the same `local-whisper` and `local-nemotron` plugins as the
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

The server is intentionally run from the source checkout and is excluded from
the PyInstaller desktop bundles.  Updating or operating the centrally managed
server should therefore not require rebuilding or distributing the desktop
application.

On Windows, use `requirements_win_cuda.txt` or `requirements_win_cpu.txt`
instead. No separate server requirements installation is needed.

Fetch the bundled Nemotron checkpoint with `git lfs pull` when preparing the source checkout. The server loads it from the plugin directory offline.

The configured Whisper directory contains one subdirectory per model, each
with a `model.bin`. Worker settings belong to the server administrator and are
not taken from the desktop configuration or remote job options.

Each plugin reads its own YAML file from `plugin_settings_dir`, defaulting to
`plugin-settings/` beside the server configuration. Relative paths for this
setting are resolved against the server configuration file, not the working
directory. For example:

```yaml
# plugin-settings/local-whisper.yml
device: cpu
cpu_threads: 8
vad_threshold: 0.5
```

```yaml
# plugin-settings/local-nemotron.yml
device: cuda
```

`device: auto` selects the available hardware and retries a failed GPU task
once on the server's CPU. This applies only to classified GPU errors and
worker crashes after CUDA was selected. It never changes saved settings:
the next task or job tries the configured hardware again. An explicit `cuda`
setting fails if unusable; `cpu` always uses the CPU. No retry prompts are shown.

Worker options are configured exclusively in the corresponding plugin file.
Missing files or fields use that plugin's own defaults. Central worker options
such as `force_cpu`, `cpu_threads` and `vad_threshold` are not accepted in the
server configuration. Restart after editing settings.
See the [plugin guide](../plugins/README.md) for schema ownership and
the distinction between configuration and plugin installation.

## Queue and upload protocol

Reserve a job without audio:

```http
POST /v1/audio/jobs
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
      "model": "local-whisper/precise",
      "options": {"language": "de"}
    }
  ],
  "audio": {"filename": "interview.flac", "size": 12345678}
}
```

Nemotron estimates the speaker count automatically, including when a client supplies `num_speakers`.

The response contains `job_id`, `job_token`, `state`, and `position`. Poll with
the token in `X-noScribe-Job-Token`. Once the state is `ready_for_upload`, send
the FLAC bytes as the raw request body:

Reservation JSON is limited to 64 KiB and one workflow contains at most two
tasks (one diarization and one transcription request).

```http
POST /v1/audio/jobs/{job_id}/audio
X-noScribe-Job-Token: <job_token>
Content-Type: audio/flac
Content-Length: 12345678
```

The NDJSON response contains progress and segment events, one `task_result`
per operation, and a final `result`. There is no endpoint for downloading a
previous result.

A CPU retry starts the same task again with a `task_started` event containing
`retry: true`. Clients must discard the earlier segments of that task before
consuming its replacement output. Uploading or running jobs enter `cancelling`
on cancellation; their execution slot remains occupied until cleanup finishes.

For simple integrations, the server also exposes the OpenAI-shaped paths
`POST /v1/audio/transcriptions` and `POST /v1/audio/diarizations`. They accept
one raw FLAC request body and query parameters such as `model` and
`language`, and return the same NDJSON event stream. These convenience routes
do not queue: they return HTTP 429 with `Retry-After` when the execution slot is
occupied. They deliberately do not claim full OpenAI multipart compatibility;
clients needing reliable waiting and combined processing should use the job
protocol.

At most 50 reservations wait by default. A ready client has 30 seconds to
begin its upload. Queued reservations must keep polling and expire when
abandoned. Audio is not accepted while a reservation waits.

## Zero-retention controls

Production configuration should use a size-limited tmpfs such as `/run` and
set `require_tmpfs: true`. Uploaded FLAC and derived WAV files receive random
private names, are deleted in all normal completion and error paths, and stale
files with those generated names are removed at startup. Terminal job metadata
is removed after a short TTL.

The server verifies actual byte count, FLAC format, decoded duration,
upload time, and processing time. It disables process core dumps when launched
through its module entry point. For the zero-retention claim to include memory
pressure, disable swap on the host or use encrypted swap; tmpfs pages can
otherwise be swapped out by Linux.

The server never logs request bodies, filenames, transcript text, tokens, or
worker tracebacks. Uvicorn access logging is disabled by the supplied entry
point. Apply the same rule to reverse-proxy and monitoring configuration.
Failed jobs can report diagnostic metadata such as the exception type, worker
stage, and device to the client. Exception messages and server tracebacks are
omitted.

## Reverse proxy

`deploy/nginx/noscribe.conf.example` shows the relevant transport settings.
Its `auth_request` target is intentionally a placeholder for the institution's
identity/API-key gateway. Authentication, revocation, rate limits, and audit
policy belong there, not in noScribe.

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
