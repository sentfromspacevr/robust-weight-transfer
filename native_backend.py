"""Versioned ctypes ABI. No Python extension modules or external packages."""
import ctypes as ct
import sys
from pathlib import Path
import platform
import struct
import sysconfig

import numpy as np

ABI_VERSION = 2
INT_MAX = (1 << 31) - 1


class NativeError(RuntimeError):
    pass


class NativeCallError(NativeError):
    def __init__(self, operation, detail, status):
        super().__init__('%s: %s (status %d)' % (operation, detail, status))
        self.detail = detail


def platform_key():
    """Identify the Python/Blender process, including x64 emulation on ARM."""
    system = platform.system().lower()
    if struct.calcsize('P') != 8:
        raise NativeError('Only 64-bit Blender processes are supported')
    build = sysconfig.get_platform().lower()
    if system == 'windows':
        # get_platform uses the architecture of the Python build, not the host CPU.
        arch = 'arm64' if build == 'win-arm64' else 'x64' if build == 'win-amd64' else None
    else:
        multiarch = (sysconfig.get_config_var('MULTIARCH') or '').lower()
        process = (multiarch or build) if system == 'linux' else build
        if 'universal' in process:
            process = platform.machine().lower()  # uname reflects Rosetta execution
        if 'aarch64' in process or 'arm64' in process:
            arch = 'arm64'
        elif 'x86_64' in process or 'amd64' in process:
            arch = 'x64'
        else:
            arch = None
    if system not in ('windows', 'linux', 'darwin') or arch is None:
        raise NativeError('Unsupported Blender process: %s / %s' % (system, build))
    if system == 'windows' and hasattr(sys, 'getwindowsversion'):
        version = sys.getwindowsversion()
        if version.major < 10 or (arch == 'arm64' and version.build < 22000):
            raise NativeError('Windows 10 x64 or Windows 11 ARM64 is required')
    if system == 'darwin':
        version = platform.mac_ver()[0]
        if version and int(version.split('.')[0]) < 11:
            raise NativeError('macOS 11 or newer is required')
    if system == 'linux':
        libc, version = platform.libc_ver()
        if libc != 'glibc' or tuple(int(x) for x in version.split('.')[:2]) < (2, 28):
            raise NativeError('Linux with glibc 2.28 or newer is required')
    return {'darwin': 'macos'}.get(system, system) + '-' + arch


def library_path():
    key = platform_key()
    suffix = '.dll' if key.startswith('windows') else '.dylib' if key.startswith('macos') else '.so'
    return Path(__file__).resolve().parent / 'bin' / key / ('rwt_native' + suffix)


def array(value, dtype, shape, name):
    """Canonicalize inputs; ndpointer checks the resulting ABI buffers again."""
    a = np.asarray(value)
    if a.ndim != len(shape) or any(n is not None and a.shape[i] != n for i, n in enumerate(shape)):
        raise ValueError('%s must have shape %s, got %s' % (name, shape, a.shape))
    if a.size > INT_MAX or any(n > INT_MAX for n in a.shape):
        raise ValueError('%s exceeds native index limits' % name)
    if dtype == np.int32 and a.dtype.kind not in 'iu':
        raise ValueError('%s must contain integer indices' % name)
    if dtype == np.uint8 and not np.all((a == 0) | (a == 1)):
        raise ValueError('%s must contain only 0 or 1' % name)
    if dtype == np.int32 and a.size and not np.can_cast(a.dtype, np.int32):
        if np.min(a) < 0 or np.max(a) > INT_MAX:
            raise ValueError('%s contains an index out of bounds' % name)
    return np.require(a, dtype=dtype, requirements=['C', 'A'])


class NativeLibrary:
    def __init__(self, path=None):
        path = Path(path) if path is not None else library_path()
        if not path.is_absolute():
            raise NativeError('Native library path must be absolute')
        if not path.is_file():
            raise NativeError('Missing native library: %s. Install the complete release ZIP.' % path)
        try:
            self.lib = ct.CDLL(str(path))
            self.lib.rwt_abi_version.argtypes = []
            self.lib.rwt_abi_version.restype = ct.c_uint32
            actual = self.lib.rwt_abi_version()
            if actual != ABI_VERSION:
                raise NativeError('Incompatible native ABI %d (expected %d)' % (actual, ABI_VERSION))
            self._signatures()
        except (OSError, AttributeError) as exc:
            raise NativeError('Cannot load native library %s: %s' % (path.name, exc)) from exc

    def _signatures(self):
        f = np.ctypeslib.ndpointer(dtype=np.float32, flags=('C_CONTIGUOUS', 'ALIGNED'))
        i = np.ctypeslib.ndpointer(dtype=np.int32, flags=('C_CONTIGUOUS', 'ALIGNED'))
        m = np.ctypeslib.ndpointer(dtype=np.uint8, flags=('C_CONTIGUOUS', 'ALIGNED'))
        fo = np.ctypeslib.ndpointer(dtype=np.float32, flags=('C_CONTIGUOUS', 'ALIGNED', 'WRITEABLE'))
        io = np.ctypeslib.ndpointer(dtype=np.int32, flags=('C_CONTIGUOUS', 'ALIGNED', 'WRITEABLE'))
        mo = np.ctypeslib.ndpointer(dtype=np.uint8, flags=('C_CONTIGUOUS', 'ALIGNED', 'WRITEABLE'))

        class OptionalWeights(f):
            @classmethod
            def from_param(cls, value):
                return None if value is None else super().from_param(value)

        class OptionalResult(fo):
            @classmethod
            def from_param(cls, value):
                return None if value is None else super().from_param(value)

        n, d, b = ct.c_int64, ct.c_double, ct.c_uint8
        definitions = {
            'match': [f,n,i,n,f,f,n,f,OptionalWeights,n,d,d,b,mo,OptionalResult],
            'inpaint': [f,n,i,n,f,n,m,b,fo],
            'diagnose': [f,n,i,n,m,b,io,mo],
            'smooth': [f,n,i,n,f,n,m,n,d,d,fo],
            'limit_mask': [f,n,n,i,n,n,n,fo],
        }
        for name, args in definitions.items():
            fn = getattr(self.lib, 'rwt_' + name)
            fn.argtypes = args + [ct.POINTER(ct.c_char), n]
            fn.restype = ct.c_int32

    def call(self, name, *args):
        error = ct.create_string_buffer(2048)
        status = getattr(self.lib, 'rwt_' + name)(*args, error, len(error))
        if status:
            raise NativeCallError(name, error.value.decode('utf-8', 'replace'), status)
