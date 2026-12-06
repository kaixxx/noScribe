# noScribe in Docker

`docker/Dockerfile` builds an image that runs noScribe
without its window: audio in, transcript out. It is meant for servers, batch
jobs and machines where installing Python, PyTorch and the models by hand is
not wanted. For desktop use, the regular installers from
[noscribe.de](https://noscribe.de) are the more comfortable choice.

The standalone API server dependencies (`fastapi`, `python-multipart` and `uvicorn`) are excluded
from the default CLI build, as is PyInstaller. The same Dockerfile has a
dedicated `server` target. The native API uses `/noscribe`. Check the
loopback worker at `http://127.0.0.1:8766/noscribe/health` and set the
desktop profile to the HTTPS proxy URL ending in `/noscribe`. OpenAI-compatible
transcription clients use the proxy URL ending in `/v1`.
See the [server image guide](../noScribe/server/README.md#docker-on-linux)
for its build, configuration and deployment.

Everything runs locally inside the container. The image contains the Whisper
and the Nemotron diarization model, so nothing is downloaded at runtime and no audio leaves
the machine. (Only the GUI mode contacts GitHub on start to look for a new
noScribe release, as the desktop app does; `check_for_update` in `config.yml`
turns that off.)

- CPU by default; an NVIDIA GPU variant is described under
  [GPU (CUDA)](#gpu-cuda-experimental)
- amd64 (x86_64) only; see [Apple Silicon and ARM](#apple-silicon-and-arm)
- about 3 GB to download, about 8 GB on disk
- transcription takes roughly 1.5 times the length of the recording on a
  desktop CPU

## Build

Run this in the repository root:

```bash
docker build -f docker/Dockerfile -t noscribe .
```

The build downloads both Whisper models from Hugging Face, pinned to a fixed
revision and verified by SHA-256:

| Model     | Source                                                |
|-----------|-------------------------------------------------------|
| `precise` | `dropbox-dash/faster-whisper-large-v3-turbo` (fp16), the default |
| `fast`    | `mukowaty/faster-whisper-int8` (large-v3-turbo, int8) |

Run `git lfs pull` before building to materialize the bundled Nemotron checkpoint.

A local `models/` folder is ignored (see `docker/Dockerfile.dockerignore`).

## Usage

Mount the folder containing your audio at `/data`, the working directory
inside the container. The transcript is written next to the audio file:

```bash
docker run --rm -v "$PWD:/data" noscribe interview.mp3 interview.html --language de
```

The output format follows the file extension: `.html`, `.txt` or `.vtt`. All
command line options of noScribe work, for example:

```bash
docker run --rm -v "$PWD:/data" noscribe interview.mp3 interview.txt \
  --model fast --speaker-detection 2 --start 00:01:00 --stop 00:10:00
```

```bash
docker run --rm noscribe --help         # all options
docker run --rm noscribe --help-models  # installed Whisper models
```

`--no-gui` is added automatically.

In PowerShell, write `${PWD}` instead of `$PWD`.

### Apple Silicon and ARM

The image is built for amd64 only. The pinned `docker/requirements.lock`
contains `torchaudio==2.8.0+cpu`, which exists only for x86_64, and
`torchcodec==0.7.0` has no Linux aarch64 wheel. On Apple Silicon and other ARM
machines, build and run it as an amd64 image, which works through emulation
but is slow (the GPU variant is amd64 only as well):

```bash
docker build --platform linux/amd64 -f docker/Dockerfile -t noscribe .
docker run --rm --platform linux/amd64 -v "$PWD:/data" noscribe interview.mp3 interview.html
```

### File permissions on Linux

The container runs as UID 1000. If your user has a different UID, pass it so
that the transcript belongs to you:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/data" noscribe interview.mp3 interview.html
```

### Settings and additional models

noScribe keeps its `config.yml` in `/config/noScribe`. Mount a volume there to
keep settings between runs. Additional Whisper models in CTranslate2 format go
into `/config/noScribe/whisper_models/<name>/` and can then be selected with
`--model <name>`:

```bash
docker run --rm -v noscribe-config:/config -v "$PWD:/data" noscribe interview.mp3 interview.html
```

## GUI mode (experimental)

With `gui` as the first argument the regular noScribe window is started
instead. This needs an X server on the host that is passed into the
container. So far it has only been tested on Windows 11 with Docker Desktop,
which provides one through WSLg (PowerShell):

```powershell
docker run --rm -e DISPLAY=:0 `
  -v /run/desktop/mnt/host/wslg/.X11-unix:/tmp/.X11-unix `
  -v "C:\Users\you\Documents\Interviews:/data" `
  -v noscribe-config:/config `
  noscribe gui
```

The container has its own file system. The file dialogs inside noScribe only
see what was mounted with `-v`: open audio files from `/data` and save
transcripts there. Anything saved elsewhere is gone when the window closes.
More folders can be mounted under their own names, for example
`-v "D:\Recordings:/recordings"`.

Limitations: the noScribe Editor is not part of the image, and links cannot
open a browser from inside the container.

## GPU (CUDA, experimental)

For NVIDIA GPUs the same image can be built with the CUDA 12.8 build of
PyTorch. The CUDA libraries (cuBLAS, cuDNN) come as pip packages with
PyTorch, so no CUDA base image is needed. The variant has its own lock file,
`docker/requirements-cu128.lock`. noScribe picks the GPU automatically.

```bash
docker build -f docker/Dockerfile --build-arg TORCH_VARIANT=cu128 -t noscribe:cuda .
docker run --rm --gpus all -v "$PWD:/data" noscribe:cuda interview.mp3 interview.html --language de
```

The host needs a current NVIDIA driver. On Linux, Docker also needs the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
for `--gpus all`. On Windows, Docker Desktop with WSL2 and the NVIDIA driver
is enough.

- about 17 GB on disk
- tested with an RTX 3070 on Windows 11 (Docker Desktop, WSL2): 3 minutes of
  audio with `precise` and speaker detection in 32 seconds
- not yet tested on native Linux with the NVIDIA Container Toolkit

## Published image

`.github/workflows/docker-image.yml` builds the CPU image, runs a short
transcription as a smoke test and pushes it to the GitHub Container Registry
of the repository owner, `ghcr.io/<owner>/noscribe`:

| Trigger                                  | Tags                 |
|------------------------------------------|----------------------|
| push of a release tag `v<version>`, e.g. `v0.8.1` | `0.8.1`, plus `latest` for the newest stable release |
| manual run with "push" ticked            | `sha-<commit>`, plus `edge` on `main`; on a release tag, also its version and eligible `latest` |
| manual run without "push"                | nothing, build and test only |

The "push" checkbox also applies when manually running on a release tag.
`latest` is reserved for the highest numeric stable version and image revision
(`-r<N>`) currently tagged in the repository. Prerelease and flavor tags do
not receive it. Remote tags are checked again immediately before pushing
`latest`, so rebuilding an older release cannot replace a newer one.

Docker Hub is an optional second target: once the repository secret
`DOCKERHUB_TOKEN` (a Docker Hub access token) exists, the same tags are also
pushed to `<account>/noscribe`. The account is the repository variable
`DOCKERHUB_USERNAME`, or the repository owner if it is not set.

The package on ghcr.io is created private on the first push and has to be
made public once in its package settings. The GPU variant is not published.

## Image tags

The naming scheme below is the proposed one for images built from this
Dockerfile, including later revisions and flavors; the workflow above
currently uses only the version, `latest` and `edge`.

```
<noScribe version>[-r<N>][-<flavor>]
```

- **noScribe version**: the upstream release the image contains, without a
  leading `v` (`0.7.2`).
- **`-r<N>`**: build revision for that noScribe version, starting at `r1`. It
  increases whenever the image changes while noScribe stays the same: new
  `requirements.lock`, new base image, changed entrypoint, different model
  revision.
- **`-<flavor>`**: image variant. The default (headless, CPU, models included)
  has no suffix.

| Tag                  | Points to                                          | Moves? |
|----------------------|----------------------------------------------------|--------|
| `0.7.2-r1`           | exactly this build, default flavor                 | never  |
| `0.7.2-r1-gui`       | exactly this build, `gui` flavor                   | never  |
| `0.7.2`, `0.7.2-gui` | latest revision for noScribe 0.7.2                 | yes    |
| `latest`, `gui`      | latest revision of the latest noScribe version     | yes    |
| `edge`, `edge-gui`   | current `main`, not a release                      | yes    |

Use a full `X.Y.Z-rN[-flavor]` tag wherever reproducibility matters.

| Flavor   | Content                                           | Status  |
|----------|---------------------------------------------------|---------|
| *(none)* | headless CLI, CPU, both Whisper models            | built   |
| `gui`    | default plus noScribe Editor and GUI dependencies | experimental |
| `cuda`   | NVIDIA GPU build (CUDA PyTorch wheels, own lock file) | experimental |
| `slim`   | without Whisper models                            | idea    |

Flavors are not combined (`-cuda-gui`) unless there is a concrete need; every
combination multiplies the build matrix.

A release is a git tag `v<noScribe version>-r<N>` (for example `v0.7.2-r1`);
the image tag is the git tag without the `v`. Branch builds are published only
when manually requested with "push"; pull-request builds are never pushed.

## Python dependencies

`environments/requirements_linux.txt` leaves most versions open, so two builds
a few weeks apart can end up with different packages. For the image,
`docker/requirements.lock` records the exact package set of the last tested
build. The build installs the requirements constrained to that set and fails
if the result differs, for example after `requirements_linux.txt` changed.

Regenerate the lock files when the package set changes:

- the build fails with "installed packages differ from docker/...lock",
  usually because `requirements_linux.txt` changed
- `docker/constraints.txt`, `TORCH_VERSION` or `PYTHON_VERSION` changed
- you want newer package versions

Changes to the noScribe code, the entrypoint or the models do not need it.
Each variant has its own lock file, and such a change affects both, so
regenerate both:

```bash
docker/update-lock.sh          # docker/requirements.lock
docker/update-lock.sh cu128    # docker/requirements-cu128.lock
docker build -f docker/Dockerfile -t noscribe .
docker build -f docker/Dockerfile --build-arg TORCH_VARIANT=cu128 -t noscribe:cuda .
```

Test both images, the CUDA one on a GPU, before committing the new lock
files. Pins that must survive regeneration belong in `docker/constraints.txt`,
each with its reason. At the moment that is `av<19`: PyAV 19 removed an
argument that faster-whisper 1.2.1 still passes.

## Not to be confused with the root Dockerfile

The `Dockerfile` in the repository root is unrelated to this image. It is the
build environment that `generate_linux_binary.sh` uses for the PyInstaller
binary and tags its image `noscribe-pyinstaller`, so it does not replace the
image built here.

## Files

| File                             | Purpose                                         |
|----------------------------------|-------------------------------------------------|
| `docker/Dockerfile`              | the image described here                        |
| `docker/Dockerfile.dockerignore` | keeps `.git`, tests and local models out        |
| `docker/entrypoint.sh`           | starts noScribe headless, or the GUI with `gui` |
| `docker/constraints.txt`         | hand-maintained version pins                    |
| `docker/requirements.lock`       | generated package list of the tested image      |
| `docker/requirements-cu128.lock` | the same for the GPU (CUDA) variant             |
| `docker/requirements-server.lock` | additional pinned API dependencies for the CUDA server target |
| `docker/update-lock.sh`          | regenerates the lock files                      |
| `.github/workflows/docker-image.yml` | builds, tests and publishes the CPU image   |
| `docker/image_release.py`        | checks which stable release may publish `latest` |
