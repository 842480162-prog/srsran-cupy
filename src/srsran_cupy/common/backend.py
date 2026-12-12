"""Array backend: CuPy if available, else NumPy. Handles Windows pip CUDA DLL paths."""
import glob
import os
import sys
import warnings

if sys.platform == "win32":
    _dirs = glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin"))
    _dll_handles = [os.add_dll_directory(d) for d in _dirs]
    os.environ["PATH"] = os.pathsep.join(_dirs + [os.environ.get("PATH", "")])
    if _dirs and "CUDA_PATH" not in os.environ:
        os.environ["CUDA_PATH"] = os.path.dirname(_dirs[0])

_requested = os.environ.get('SRSRAN_CUPY_BACKEND', 'auto').lower()
if _requested not in ('auto', 'numpy', 'cupy'):
    raise ValueError('SRSRAN_CUPY_BACKEND must be auto, numpy or cupy')
GPU = False
if _requested != 'numpy':
    try:
        import cupy as xp
        if not xp.cuda.runtime.getDeviceCount():
            raise RuntimeError('No CUDA device')
        GPU = True
    except (ImportError, OSError, RuntimeError) as exc:
        if _requested == 'cupy':
            raise RuntimeError('CuPy was requested but is unavailable') from exc
        if not isinstance(exc, ModuleNotFoundError):
            warnings.warn('Using NumPy: %s' % exc)
if not GPU:
    import numpy as xp


def to_host(a):
    return xp.asnumpy(a) if GPU else a
