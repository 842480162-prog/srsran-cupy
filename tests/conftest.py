"""Select one backend before collection, including for a plain pytest invocation."""
import os

import pytest

os.environ.setdefault("SRSRAN_CUPY_BACKEND", "numpy")


def pytest_configure(config):
    backend = os.environ["SRSRAN_CUPY_BACKEND"]
    if backend not in {"numpy", "cupy"}:
        raise pytest.UsageError("Tests require SRSRAN_CUPY_BACKEND=numpy or cupy")
    if not config.option.markexpr:
        config.option.markexpr = "not gpu" if backend == "numpy" else "not cpu"


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    for item in items:
        if item.get_closest_marker("cpu") and item.get_closest_marker("gpu"):
            raise pytest.UsageError(f"Conflicting backend markers on {item.nodeid}")
