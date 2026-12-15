"""Group 5: 信道估计与频域均衡包。"""

from .equalization import (
    DetectionAlgorithm,
    DetectionConfig,
    EqualizationResult,
    MMSEDetector,
    ZFDetector,
    apply_cbf16,
    equalize,
    float32_to_bf16,
    is_supported,
)

__all__ = [
    "DetectionAlgorithm",
    "DetectionConfig",
    "EqualizationResult",
    "MMSEDetector",
    "ZFDetector",
    "apply_cbf16",
    "equalize",
    "float32_to_bf16",
    "is_supported",
]
