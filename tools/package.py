"""Deterministic Blender add-on ZIP with an explicit allowlist."""
import argparse
from pathlib import Path
import zipfile

ROOT=Path(__file__).resolve().parents[1]
RUNTIME=['__init__.py','util.py','weighttransfer.py','native_backend.py','blender_adapter.py',
         'third-logo-icon.png','LICENSE','THIRD_PARTY_NOTICES.txt']
PLATFORMS=['windows-x64','windows-arm64','macos-x64','macos-arm64','linux-x64','linux-arm64']


def write_zip(path, entries):
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as out:
        for name, data in sorted(entries.items()):
            info=zipfile.ZipInfo(name,date_time=(2020,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            info.external_attr=0o100644 << 16
            out.writestr(info,data)


def package(dest,version):
    entries={p:(ROOT/p).read_bytes() for p in RUNTIME}
    for key in PLATFORMS:
        ext='.dll' if key.startswith('windows') else '.dylib' if key.startswith('macos') else '.so'
        path=ROOT/'bin'/key/('rwt_native'+ext)
        entries[str(path.relative_to(ROOT))]=path.read_bytes()
    dest.mkdir(parents=True,exist_ok=True)
    prefix='robust_weight_transfer/'
    write_zip(dest/('robust-weight-transfer-'+version+'.zip'),{prefix+k:v for k,v in entries.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--version',required=True);p.add_argument('--dest',type=Path,default=ROOT/'dist');a=p.parse_args()
    if not a.version or any(c not in '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-_' for c in a.version):
        p.error('version contains unsafe filename characters')
    package(a.dest,a.version)
