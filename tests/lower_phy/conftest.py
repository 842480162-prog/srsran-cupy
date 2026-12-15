"""Keep the original Python-only standalone OFDM scripts usable without pytest."""
import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    for item in items:
        if item.path.parent.name != "lower_phy":
            continue
        if item.name in {"test_no_host_table_upload_on_warm_path", "test_stream_workspace_isolation"}:
            item.add_marker(pytest.mark.gpu)
        if item.path.name == "test_ofdm_vectors.py":
            item.add_marker(pytest.mark.vectors)
