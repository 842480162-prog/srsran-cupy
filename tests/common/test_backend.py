import os
import sys

from srsran_cupy.common import backend


def test_requested_array_library():
    requested = os.environ["SRSRAN_CUPY_BACKEND"]
    assert backend.xp.__name__ == requested
    assert backend.GPU == (requested == "cupy")
    if not backend.GPU:
        assert "cupy" not in sys.modules
    assert backend.to_host(backend.xp.arange(4) ** 2).tolist() == [0, 1, 4, 9]


def test_numpy_public_imports_do_not_probe_cupy():
    """A missing CuPy installation must not hide an eager import attempt."""
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    code = """
import sys
sys.path.insert(0, 'src')
def check(event, args):
    if event == 'import' and args[0].split('.')[0] == 'cupy':
        raise AssertionError('NumPy code attempted to import CuPy')
sys.addaudithook(check)
import importlib
sys.path.insert(0, 'tools')
from registry import MODULES, PYTEST_ONLY
for name in [m.package for m in MODULES.values()] + [m["package"] for m in PYTEST_ONLY.values()]:
    importlib.import_module("srsran_cupy." + name)
from srsran_cupy.common import backend
assert backend.xp.__name__ == 'numpy'
assert 'cupy' not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code], cwd=root,
                   env=dict(os.environ, SRSRAN_CUPY_BACKEND="numpy"), check=True)
