"""Pinned, offline-first ASR assets. Only explicit installation may use the network."""
import hashlib
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


@dataclass(frozen=True)
class Asset:
    repo: str
    revision: str
    filename: str
    sha256: str

    def verify(self, path):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != self.sha256:
                raise ValueError(f"SHA-256 mismatch: {path}")
        return path

    def install(self, directory, progress=None):
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / self.filename
        if target.exists():
            return self.verify(target)
        url = f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.filename}"
        with NamedTemporaryFile(dir=directory, delete=False) as tmp:
            partial = Path(tmp.name)
        try:
            with urlopen(url, timeout=60) as response, partial.open("wb") as out:
                while block := response.read(1024 * 1024):
                    out.write(block)
                    if progress:
                        progress(out.tell())
            self.verify(partial).replace(target)
            return target
        finally:
            partial.unlink(missing_ok=True)


BUNDLED = {
    "fast": Asset("cstr/cohere-transcribe-2.0-nano-GGUF",
                  "e6ea048e799a67d0d41085ccb48d72f34a6aaecb", "cohere-transcribe-2-nano-q8_0.gguf",
                  "190d17c4cc5eb57cea55d4b8dae41ec1c033c6f7e8a7bd1efcd526d0cc4e9037"),
    "precise": Asset("cstr/cohere-transcribe-2.0-GGUF",
                     "22225efed010d41d55c7b6e188111088fab07be4", "cohere-transcribe-2-q5_k.gguf",
                     "f13ebce25f139a2cff7055b185a54238bc63f47f849ca41cedc5592a9761bb41"),
    "vad": Asset("cstr/silero-vad-GGUF",
                 "baa429e63d02402131ff3ed4369e9b40d4981627", "ggml-silero-v6.3.0.bin",
                 "93ecafbf3a42360a17ae2149ed24745587ce599d981c386ea48ab6fabcffdbd1"),
}
WHISPER = Asset("ggerganov/whisper.cpp",
                "5359861c739e955e79d9a303bcbc70fb988958b1", "ggml-large-v3-turbo.bin",
                "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69")
WHISPER_SIZE_BYTES = 1_624_555_275
WHISPER_MODEL_ID = "Whisper - more languages"
WHISPER_LABEL = "more languages (Whisper)"
MODEL_LABELS = {
    "precise": "precise (Cohere 2b)",
    "fast": "fast (Cohere nano)",
    WHISPER_MODEL_ID: WHISPER_LABEL,
}
COHERE_LANGUAGES = frozenset("ar de el en es fr it ja ko nl pl pt vi zh".split())
ROOT = Path(__file__).resolve().parent.parent / "models"
VAD_PATH = ROOT / "vad" / BUNDLED["vad"].filename


def bundle_files(root=ROOT):
    yield str(root / "LICENSE-Apache-2.0.txt"), "models"
    yield str(root / "vad" / "LICENSE"), "models/vad"
    for name, asset in BUNDLED.items():
        folder = root / name
        yield str(asset.verify(folder / asset.filename)), f"models/{name}"
        yield str(folder / "NOSCRIBE_README.txt"), f"models/{name}"


if __name__ == "__main__":
    for key, asset in BUNDLED.items():
        print(asset.install(ROOT / key))
