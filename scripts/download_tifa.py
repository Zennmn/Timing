"""Explicit setup only. Pinned native TIFA and isolated non-Torch dependencies."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_support import _atomic_replace, atomic_write_json, error_tail, fetch, file_matches, sha256_file
from download_unidic import install as install_dictionary

ROOT=Path(__file__).resolve().parent.parent
FOLDER=ROOT/'models/tifa'
REVISION='715dd16ca3d2d67bb0c298e4fa068f7df033769c'
MODEL_SHA='6da6832cd2cb981aae1ccc2d9330f8f7c085ce7977d1eb13bff63531d038a88b'
RUNTIME_DIR = 'runtime-v1.0.1'
VED_MODEL = 'VED-2026.10'
VED_SHA = '94d64ed411c03e6de15c7eb973051b86ffbd97a61f3d71243cc10f51b6dd2a1b'
MODEL_ASSETS = (
    'model.pt', 'config.yaml', 'vocabulary.json',
    'dictionaries/japanese_dict_full.txt', 'dictionaries/ds_cmudict-07b.txt',
    'dictionaries/ds-zh-pinyin-lite.txt', 'dictionaries/jyutping_dict.txt',
    'assets/LstmG2p-Eng/char.json', 'assets/LstmG2p-Eng/config.json',
    'assets/LstmG2p-Eng/decoder.onnx', 'assets/LstmG2p-Eng/encoder.onnx',
    'assets/LstmG2p-Eng/phonemes.json',
)


def unpack_strip(archive, target):
    assets = {}
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            parts = Path(item.filename).parts[1:]
            if item.is_dir() or not parts:
                continue
            dest = target.joinpath(*parts)
            if not dest.resolve().is_relative_to(target.resolve()):
                raise ValueError('unsafe archive')
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
                staged = Path(temp) / dest.name
                with z.open(item) as source, staged.open('wb') as output:
                    shutil.copyfileobj(source, output)
                assets[dest.relative_to(FOLDER).as_posix()] = {
                    'sha256': sha256_file(staged), 'bytes': staged.stat().st_size,
                }
                _atomic_replace(staged, dest)
    return assets


def _zip_valid(path):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('压缩包内部校验失败。')


def _read_manifest():
    try:
        manifest = json.loads((FOLDER / 'manifest.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return manifest if isinstance(manifest, dict) else {}


def _assets_ok(assets, required):
    if not isinstance(assets, dict) or not set(required).issubset(assets):
        return False
    for name, asset in assets.items():
        path = FOLDER / name
        if not path.resolve().is_relative_to(FOLDER.resolve()) or not isinstance(asset, dict):
            return False
        expected = asset.get('sha256')
        if not isinstance(expected, str) or len(expected) != 64:
            return False
        if not file_matches(path, sha256=expected, size=asset.get('bytes')):
            return False
    return True


REQUIRED_ASSETS = (*MODEL_ASSETS, f'{RUNTIME_DIR}/inference/api.py',
                   *(f'{VED_MODEL}/{name}' for name in ('model.pt', 'config.yaml', 'vocabulary.json')))


def _manifest_ok():
    manifest = _read_manifest()
    return (
        manifest.get('runtime_revision') == REVISION
        and manifest.get('runtime_directory') == RUNTIME_DIR
        and manifest.get('release_sha256') == MODEL_SHA
        and manifest.get('voice_event_detector') == VED_MODEL
        and manifest.get('voice_event_sha256') == VED_SHA
        and _assets_ok(manifest.get('assets'), REQUIRED_ASSETS)
    )


def _prepare_assets():
    cache = ROOT / 'models/.downloads'
    manifest = _read_manifest()
    recorded = manifest.get('assets')
    assets = {}
    if manifest.get('release_sha256') == MODEL_SHA and isinstance(recorded, dict):
        assets = {name: recorded[name] for name in MODEL_ASSETS if name in recorded}
    if not _assets_ok(assets, MODEL_ASSETS):
        cached = ROOT / '.runtime/research-assets/TIFA-1.0-ST.zip'
        archive = cached if cached.exists() else cache / 'TIFA-1.0-ST.zip'
        fetch('https://github.com/openvpi/TIFA/releases/download/v1.0.0/TIFA-1.0-ST.zip', archive,
              expected_sha256=MODEL_SHA, label='TIFA 模型包')
        assets = unpack_strip(archive, FOLDER)
    else:
        print('TIFA-1.0-ST 权重和词典校验通过，继续使用现有文件。', flush=True)

    # Publish the new paths through the manifest only after both downloads and
    # the dependency check succeed. Existing workers can keep using runtime/.
    source = fetch(f'https://codeload.github.com/openvpi/TIFA/zip/{REVISION}',
                   cache / f'TIFA-{REVISION}.zip', label='TIFA v1.0.1 运行库源码', validate=_zip_valid)
    detector = fetch(f'https://github.com/openvpi/TIFA/releases/download/v1.0.1/{VED_MODEL}.zip',
                     cache / f'{VED_MODEL}.zip', expected_sha256=VED_SHA, label='TIFA 声音事件检测模型')
    assets.update(unpack_strip(source, FOLDER / RUNTIME_DIR))
    assets.update(unpack_strip(detector, FOLDER / VED_MODEL))
    return {'source': 'https://github.com/openvpi/TIFA', 'runtime_revision': REVISION,
            'runtime_directory': RUNTIME_DIR, 'model': 'TIFA-1.0-ST', 'release_sha256': MODEL_SHA,
            'voice_event_detector': VED_MODEL, 'voice_event_sha256': VED_SHA, 'assets': assets}


def _package_ok():
    code=("import sys; from pathlib import Path; "
          "root=Path(sys.argv[1]); sys.path[:0]=[str(root/'deps'),str(root/sys.argv[2])]; "
          "import g2pflow, onnxruntime; from inference.api import load_inference_model, load_g2p_config, "
          "load_voice_event_detector; from inference.module import VoiceEventInferenceModule, _insert_voice_events")
    env=os.environ.copy();env.update(PYTHONUTF8='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    result=subprocess.run([sys.executable,'-X','utf8','-c',code,str(FOLDER),RUNTIME_DIR],capture_output=True,
                          text=True,encoding='utf-8',errors='replace',timeout=120,env=env)
    return result.returncode==0,result.stderr[-800:]


def main():
    manifest = None
    if _manifest_ok():
        print('TIFA 本地文件校验通过，继续检查运行依赖。',flush=True)
    else:
        manifest = _prepare_assets()
        if not _assets_ok(manifest['assets'], REQUIRED_ASSETS):
            raise RuntimeError('TIFA 文件完整性校验失败，请重新运行 scripts/download_tifa.py。')

    compatible,detail=_package_ok()
    if not compatible:
        print('TIFA 运行依赖不兼容或缺少包；正在按固定清单修复。',flush=True)
        subprocess.run(['uv','pip','install','--python',sys.executable,'--target',str(FOLDER/'deps'),
                        '--no-deps','--upgrade','-r',str(ROOT/'scripts/tifa-requirements.txt')],check=True)
        compatible,detail=_package_ok()
    if not compatible:
        raise RuntimeError('TIFA 运行依赖导入失败：'+error_tail(detail))
    install_dictionary()
    if manifest is not None:
        atomic_write_json(FOLDER / 'manifest.json', manifest)
    print('TIFA 本地文件与运行依赖校验通过。',flush=True)


if __name__=='__main__':main()
