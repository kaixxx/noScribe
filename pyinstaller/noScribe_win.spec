# -*- mode: python ; coding: utf-8 -*-
import os
import sys

from PyInstaller.utils.hooks import collect_data_files
from PyInstaller.utils.hooks import collect_submodules
from PyInstaller.utils.hooks import copy_metadata

block_cipher = None
project_root = os.path.abspath(os.path.join(SPECPATH, '..'))
sys.path.insert(0, SPECPATH)
from collect_licenses import collect_license_files

# noScribe:

noScribe_datas = [] 
noScribe_binaries = []
# noScribe.main is reached through the package's lazy __getattr__, which
# PyInstaller's static analysis cannot follow -- declare it explicitly.
noScribe_hiddenimports = ['noScribe.main']

noScribe_datas += [
('../trans/', './trans/'), 
('../img/graphic_sw.png', 'img/'), 
('../LICENSE.txt', '.'), 
('../img/noScribeLogo.ico', 'img/'), 
('../prompts/prompt.yml', 'prompts/'),
('../prompts/prompt_nd.yml', 'prompts/'), 
('../README.md', '.')]
noScribe_datas += collect_data_files('customtkinter')
noScribe_datas += collect_data_files('noScribe.plugins', includes=['local_nemotron/backend.json', 'local_crispasr/backend.json', 'local_faster_whisper/backend.json'])
noScribe_datas += copy_metadata('AdvancedHTMLParser')


sys.path.insert(0, project_root)
from noScribe.plugins.local_nemotron.assets import verify_model
from noScribe.asr_assets import bundle_files
from PyInstaller.utils.hooks import collect_dynamic_libs

noScribe_datas += list(bundle_files())
noScribe_datas += collect_data_files('crispasr')
noScribe_datas += collect_data_files('faster_whisper')
noScribe_binaries += collect_dynamic_libs('ctranslate2')
noScribe_datas += collect_data_files('kernels', includes=['_internals/python_depends.json'])
noScribe_binaries += collect_dynamic_libs('crispasr')

noScribe_datas.append((str(verify_model()), 'noScribe/plugins/local_nemotron/model'))
noScribe_hiddenimports.append('librosa')  # its PyInstaller hook collects the lazy modules
noScribe_hiddenimports.append('scipy._cyutility')  # imported from SciPy's Cython extensions
noScribe_hiddenimports.append('scipy._external.array_api_compat.numpy.fft')  # dynamically imported by SciPy
noScribe_hiddenimports += collect_submodules('transformers.models.nemotron3_diarization')
noScribe_hiddenimports += collect_submodules('transformers.models.nemotron_asr_streaming')

noScribe_a = Analysis(
    ['../noScribe/__main__.py'],
    pathex=[project_root],
    binaries=noScribe_binaries,
    datas=noScribe_datas,
    hiddenimports=noScribe_hiddenimports,   # <-- use them
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    # The inference server is deployed from source and is not part of the
    # desktop application bundle.
    # Optional Torch extensions in a developer environment can otherwise
    # trigger Transformers' vision or media imports in the frozen worker.
    excludes=['noScribe.plugins.local_pyannote', 'noScribe.server', 'uvicorn',
              'torchvision', 'torchaudio', 'torchcodec'],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# This spec is shared by the CPU and CUDA environments. Collect the license
# documents of distributions actually represented in the finished analysis.
noScribe_license_datas = collect_license_files(
    noScribe_a.pure + noScribe_a.binaries + noScribe_a.datas + noScribe_a.scripts,
    workpath,
)

noScribe_pyz = PYZ(noScribe_a.pure, noScribe_a.zipped_data, cipher=block_cipher)

noScribe_exe = EXE(
    noScribe_pyz,
    noScribe_a.scripts,
    [],
    exclude_binaries=True,
    name='noScribe',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    # console=False,
    hide_console="hide-late",
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['../img/noScribeLogo.ico'],
)

# noScribeEdit is already frozen. Analyzing its private DLLs as dependencies
# of the host can replace the host's OpenSSL with the editor's incompatible ABI.
from PyInstaller.building.datastruct import Tree
editor_files = Tree(os.path.join(project_root, 'noScribeEdit'), prefix='noScribeEdit')

noScribe_coll = COLLECT(
    noScribe_exe,
    noScribe_a.binaries,
    noScribe_a.zipfiles,
    noScribe_a.datas,
    noScribe_license_datas,
    editor_files,
    strip=False,
    upx=False,
    name='noScribe'
)
