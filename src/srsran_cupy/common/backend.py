"""Array backend: CuPy if available, else NumPy. Handles Windows pip CUDA DLL paths."""
import glob
import os
import sys
import warnings

if sys.platform == "win32":
    _dirs = glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin"))
    for _d in _dirs:
        os.add_dll_directory(_d)
    os.environ["PATH"] = os.pathsep.join(_dirs + [os.environ.get("PATH", "")])
    if _dirs and "CUDA_PATH" not in os.environ:
        os.environ["CUDA_PATH"] = os.path.dirname(_dirs[0])

_force_cpu = os.environ.get("SRSRAN_CUPY_BACKEND", "").lower() == "numpy"
try:
    if _force_cpu:
        raise ImportError
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import cupy as xp  # noqa: F401
    GPU = True
except ImportError:
    import numpy as xp  # noqa: F401
    GPU = False


def to_host(a):
    return xp.asnumpy(a) if GPU else a
