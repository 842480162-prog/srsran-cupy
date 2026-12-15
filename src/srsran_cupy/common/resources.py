"""Observe process-local allocations without freeing other modules' workspaces."""
from . import backend

RESIDENT_TARGET_BYTES = 2_000_000_000


def pool_usage():
    """CuPy pool snapshot, not total device memory or an enforced limit."""
    if not backend.GPU:
        return None
    pool = backend.xp.get_default_memory_pool()
    used, reserved = pool.used_bytes(), pool.total_bytes()
    return dict(used_bytes=used, reserved_bytes=reserved,
                target_bytes=RESIDENT_TARGET_BYTES, above_target=reserved > RESIDENT_TARGET_BYTES)
