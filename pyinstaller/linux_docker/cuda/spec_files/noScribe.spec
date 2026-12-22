# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_data_files
from PyInstaller.utils.hooks import collect_submodules

# The repository, including the shared collector, is mounted at /noScribe.
sys.path.insert(0, '/noScribe/pyinstaller')
from collect_licenses import collect_license_files

datas = [('/noScribe/img/noScribeLogo.png', 'img/'), ('/noScribe/img/graphic_sw.png', 'img/'), ('/noScribe/LICENSE.txt', '.'), ('/noScribe/prompts/prompt.yml', 'prompts/'), ('/noScribe/prompts/prompt_nd.yml', 'prompts/'), ('/noScribe/README.md', '.'), ('/noScribe/trans', 'trans/')]
binaries = []
# noScribe.main is reached through the package's lazy __getattr__, which
# PyInstaller's static analysis cannot follow -- declare it explicitly.
hiddenimports = ['PIL._tkinter_finder', 'noScribe.main']

datas += collect_data_files('noScribe.plugins', includes=['local_nemotron/backend.json', 'local_crispasr/backend.json', 'local_faster_whisper/backend.json'])



sys.path.insert(0, '/noScribe')
from noScribe.plugins.local_nemotron.assets import verify_model
from noScribe.asr_assets import bundle_files
from PyInstaller.utils.hooks import collect_dynamic_libs

datas += list(bundle_files())
datas += collect_data_files('crispasr')
datas += collect_data_files('faster_whisper')
binaries += collect_dynamic_libs('ctranslate2')
datas += collect_data_files('kernels', includes=['_internals/python_depends.json'])
binaries += collect_dynamic_libs('crispasr')

datas.append((str(verify_model()), 'noScribe/plugins/local_nemotron/model'))
hiddenimports.append('librosa')  # its PyInstaller hook collects the lazy modules
hiddenimports.append('scipy._cyutility')  # imported from SciPy's Cython extensions
hiddenimports.append('scipy._external.array_api_compat.numpy.fft')  # dynamically imported by SciPy
hiddenimports += collect_submodules('transformers.models.nemotron3_diarization')
hiddenimports += collect_submodules('transformers.models.nemotron_asr_streaming')

a = Analysis(
    ['/noScribe/noScribe/__main__.py'],
    pathex=['/noScribe'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # The inference server is deployed from source and is not part of the
    # desktop application bundle.
    # Optional Torch extensions in a developer environment can otherwise
    # trigger Transformers' vision or media imports in the frozen worker.
    excludes=['noScribe.plugins.local_pyannote', 'noScribe.server', 'uvicorn',
              'torchvision', 'torchaudio', 'torchcodec'],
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
    icon=['/noScribe/img/noScribeLogo.ico'],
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
