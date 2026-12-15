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
