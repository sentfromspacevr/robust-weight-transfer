"""Fetch pinned official Blender builds and run isolated smoke tests."""
import argparse
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[1]
VERSIONS = {
    'linux-x64': ('2.93.0', '2.93.18', '3.6.23', '4.2.23', '4.5.14', '5.1.2', '5.2.2', '5.3.1'),
    'macos-arm64': ('2.93.0', '5.3.1'),
    'macos-x64': ('2.93.0', '4.5.17'),
    'windows-x64': ('2.93.0', '5.3.1'),
    'windows-arm64': ('5.3.1', '4.3.0'),
}
ARCHIVE_EXTENSIONS = {'linux': '.tar.xz', 'macos': '.dmg', 'windows': '.zip'}


def run_release(platform, version, cache):
    series = version.rsplit('.', 1)[0]
    extension = ARCHIVE_EXTENSIONS[platform.split('-', 1)[0]]
    archive = cache / f'blender-{version}-{platform}{extension}'
    if not archive.exists():
        url = f'https://download.blender.org/release/Blender{series}/{archive.name}'
        with tempfile.TemporaryDirectory(dir=cache) as download_dir:
            download = Path(download_dir) / archive.name
            subprocess.run(['curl', '--fail', '--location', '--retry', '3',
                            '--output', str(download), url], check=True)
            download.replace(archive)
    with tempfile.TemporaryDirectory(prefix='rwt-blender-') as temp:
        temp=Path(temp);mount=None
        try:
            if archive.suffix=='.dmg':
                mount=temp/'mount';mount.mkdir()
                subprocess.run(['hdiutil','attach','-nobrowse','-readonly','-mountpoint',str(mount),str(archive)],check=True)
                binary=next(mount.glob('*.app'))/'Contents/MacOS/Blender'
            else:
                dest=temp/'app';dest.mkdir()
                if archive.suffix=='.zip':
                    with zipfile.ZipFile(archive) as z:z.extractall(dest)
                    binary=next(dest.rglob('blender.exe'))
                else:
                    with tarfile.open(archive) as tar:tar.extractall(dest,filter='data')
                    binary=next(p for p in dest.rglob('blender') if p.is_file())
            env=os.environ.copy();env.update(BLENDER_USER_CONFIG=str(temp/'config'),BLENDER_USER_SCRIPTS=str(temp/'scripts'),PYTHONNOUSERSITE='1')
            subprocess.run([str(binary),'--background','--factory-startup','--python-exit-code','1','--python',str(ROOT/'tests/blender_smoke.py')],env=env,check=True,timeout=600)
        finally:
            if mount is not None:subprocess.run(['hdiutil','detach',str(mount)],check=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('platform')
    parser.add_argument('--version')
    parser.add_argument('--cache', type=Path, default=ROOT / 'build/blender-archives')
    args = parser.parse_args()
    if args.platform == 'linux-arm64' and args.version is None:
        print('UNAVAILABLE: No official Linux ARM64 release archive in the supported series as of '
              '2026-09-29; standalone native and ctypes tests required.')
    else:
        versions = VERSIONS.get(args.platform, ())
        if args.version is not None:
            versions = tuple(version for version in versions if version == args.version)
        if not versions:
            raise RuntimeError('No pinned Blender release matches request')
        args.cache.mkdir(parents=True, exist_ok=True)
        for version in versions:
            run_release(args.platform, version, args.cache)
