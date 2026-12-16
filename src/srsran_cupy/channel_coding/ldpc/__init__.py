"""5G NR LDPC segmentation, encoding, rate matching and decoding.

The public functions follow RFC 0001: ``SRSRAN_CUPY_BACKEND`` selects one
implementation before import and both backends expose the same signatures.
Unpacked bits are uint8; LLRs are int8 with positive values favouring bit zero.
"""

from ._errors import ContractError
from ._tables import lifting_sizes, provenance
from ._types import (
    FILLER_BIT,
    LLR_FINITE_MAX,
    LLR_INFINITY,
    LLR_UNKNOWN,
    VALID_LIFTING_SIZES,
    BaseGraph,
    CodeBlockMetadata,
    DecodeResult,
    DecoderConfig,
    DematchedCodeBlock,
    EncodedCodeBlock,
    EncoderConfig,
    ModulationScheme,
    RateMatchedCodeBlock,
    RxCodeBlock,
    SegmenterConfig,
    SegmentationResult,
    TransmitCodeBlock,
)


_IMPLEMENTATION = None


def _impl():
    global _IMPLEMENTATION
    if _IMPLEMENTATION is None:
        from ...common import backend

        if backend.GPU:
            from ._cupy import _CupyBackend

            _IMPLEMENTATION = _CupyBackend()
        else:
            from ._numpy import _NumpyBackend

            _IMPLEMENTATION = _NumpyBackend()
    return _IMPLEMENTATION


def backend_name() -> str:
    return _impl().backend_name


def device_name() -> str:
    return _impl().device_name


def clear_cache() -> None:
    _impl().clear_cache()


def segment_tx(transport_block, config: SegmenterConfig) -> SegmentationResult:
    return _impl().segment_tx(transport_block, config)


def segment_rx(codeword_llrs, tbs: int, config: SegmenterConfig) -> tuple[RxCodeBlock, ...]:
    return _impl().segment_rx(codeword_llrs, tbs, config)


def encode(codeblock_bits, config: EncoderConfig) -> EncodedCodeBlock:
    return _impl().encode(codeblock_bits, config)


def rate_match(encoded_bits, metadata: CodeBlockMetadata) -> RateMatchedCodeBlock:
    return _impl().rate_match(encoded_bits, metadata)


def rate_dematch(
    rate_matched_llrs,
    metadata: CodeBlockMetadata,
    *,
    new_data: bool = True,
) -> DematchedCodeBlock:
    return _impl().rate_dematch(rate_matched_llrs, metadata, new_data=new_data)


def decode(codeword_llrs, config: DecoderConfig) -> DecodeResult:
    return _impl().decode(codeword_llrs, config)


def decode_batch(codeword_llrs, config: DecoderConfig) -> tuple[DecodeResult, ...]:
    return _impl().decode_batch(codeword_llrs, config)


__all__ = [
    "BaseGraph",
    "CodeBlockMetadata",
    "ContractError",
    "DecodeResult",
    "DecoderConfig",
    "DematchedCodeBlock",
    "EncodedCodeBlock",
    "EncoderConfig",
    "FILLER_BIT",
    "LLR_FINITE_MAX",
    "LLR_INFINITY",
    "LLR_UNKNOWN",
    "ModulationScheme",
    "RateMatchedCodeBlock",
    "RxCodeBlock",
    "SegmenterConfig",
    "SegmentationResult",
    "TransmitCodeBlock",
    "VALID_LIFTING_SIZES",
    "backend_name",
    "clear_cache",
    "decode",
    "decode_batch",
    "device_name",
    "encode",
    "lifting_sizes",
    "provenance",
    "rate_dematch",
    "rate_match",
    "segment_rx",
    "segment_tx",
]
