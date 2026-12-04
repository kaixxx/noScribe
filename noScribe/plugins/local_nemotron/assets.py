"""Locate the packaged checkpoint and verify it when building a distribution."""

import hashlib
from pathlib import Path


CHECKSUMS = {
    'config.json': 'dd795ec07ffa09acf18d231aa3fa8642aa5c521760953754e02559a7413b6873',
    'processor_config.json': '91726746788a024a2f0f2f699a6c3667f0d74e6a0e9288fc44fe3018e23af68e',
    'model.safetensors': 'c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6',
}


def model_path():
    directory = Path(__file__).with_name('model')
    for filename in CHECKSUMS:
        path = directory / filename
        if not path.is_file():
            raise FileNotFoundError(f'Missing bundled Nemotron model file: {path}')
    with (directory / 'model.safetensors').open('rb') as stream:
        if stream.read(8) == b'version ':
            raise RuntimeError('Missing Nemotron weights in the checkout. Run git lfs pull.')
    return directory


def verify_model():
    directory = model_path()
    for filename, expected in CHECKSUMS.items():
        digest = hashlib.sha256()
        with (directory / filename).open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise RuntimeError(f'Checksum mismatch for the bundled Nemotron model file {filename}')
    return directory


if __name__ == '__main__':
    verify_model()
