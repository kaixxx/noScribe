# -*- mode: python ; coding: utf-8 -*-
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files
from PyInstaller.utils.hooks import collect_submodules

sys.path.insert(0, SPECPATH)
from collect_licenses import collect_license_files

datas = [('../img/graphic_sw.png', 'img'), ('../LICENSE.txt', '.'), ('../models/precise', 'models/precise/'), ('../models/fast', 'models/fast/'), ('../prompts/prompt.yml', 'prompts'), ('../prompts/prompt_nd.yml', 'prompts/'), ('../README.md', '.'), ('../trans', 'trans/')]
binaries = []
# noScribe.main is reached through the package's lazy __getattr__, which
# PyInstaller's static analysis cannot follow -- declare it explicitly.
hiddenimports = ['noScribe.main']
datas += collect_data_files('faster_whisper')
datas += collect_data_files('noScribe.plugins', includes=['local_nemotron/backend.json', 'local_whisper/backend.json'])


sys.path.insert(0, str(Path(SPECPATH).parent))
from noScribe.plugins.local_nemotron.assets import verify_model

datas.append((str(verify_model()), 'noScribe/plugins/local_nemotron/model'))
hiddenimports.append('librosa')  # its PyInstaller hook collects the lazy modules
hiddenimports.append('scipy._cyutility')  # imported from SciPy's Cython extensions
hiddenimports += collect_submodules('transformers.models.nemotron3_diarization')
hiddenimports += collect_submodules('transformers.models.nemotron_asr_streaming')

a = Analysis(
    ['../noScribe/__main__.py'],
    pathex=['..'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # The optional Voxtral stack stays out of the packaged app even when the
    # build venv has it: a partial MLX copy would let the model picker offer
    # Voxtral and then fail to run it. The inference server is deployed from
    # source and is not part of the desktop application bundle.
    # Optional Torch extensions in a developer environment can otherwise
    # trigger Transformers' vision or media imports in the frozen worker.
    excludes=['noScribe.plugins.local_pyannote', 'mlx', 'mlx_lm', 'mlx_voxtral',
              'noScribe.server', 'uvicorn', 'torchvision', 'torchaudio', 'torchcodec'],
    noarchive=False,
    optimize=0,
)
license_datas = collect_license_files(
    a.pure + a.binaries + a.datas + a.scripts,
    workpath,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='noScribe',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['../img/noScribeLogo.ico'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    license_datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='noScribe',
)
app = BUNDLE(
    coll,
    name='noScribe.app',
    icon='../img/noScribeLogo.ico',
    bundle_identifier='org.noScribe.noScribe',
    info_plist={"CFBundleShortVersionString":"0.8"},
)
