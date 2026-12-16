from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.vectors

from srsran_cupy.channel_coding import ldpc
from srsran_cupy.common import backend

from srsran_cupy.channel_coding.ldpc import (
    VALID_LIFTING_SIZES,
    BaseGraph,
    CodeBlockMetadata,
    DecoderConfig,
    EncoderConfig,
    SegmenterConfig,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VECTOR_ROOT = PROJECT_ROOT / "tests" / "vectors" / "ldpc"


def _host(value):
    return backend.to_host(value)


def _record(record_property, method, data):
    array = np.ascontiguousarray(data)
    record_property(
        "input",
        {
            "method": method,
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        },
    )


def _range_srsran(minimum: int, maximum: int, steps: int = 3) -> tuple[int, ...]:
    step = (maximum - minimum) // steps
    return tuple(range(minimum, maximum, step)) + (maximum,)


def _encoder_cases() -> list[tuple[int, BaseGraph, int, int, int]]:
    cases = [
        (index, BaseGraph.BG1, lifting_size, 22, 66)
        for index, lifting_size in enumerate(VALID_LIFTING_SIZES)
    ]
    cases.extend(
        (offset, BaseGraph.BG2, lifting_size, 10, 50)
        for offset, lifting_size in enumerate(VALID_LIFTING_SIZES, start=51)
    )
    return cases


@pytest.mark.parametrize(
    ("index", "base_graph", "lifting_size", "base_length", "full_length"),
    _encoder_cases(),
)
def test_encoder_official(
    index: int,
    base_graph: BaseGraph,
    lifting_size: int,
    base_length: int,
    full_length: int,
    record_property,
) -> None:
    root = VECTOR_ROOT / "encoder_decoder"
    messages = np.fromfile(root / f"ldpc_encoder_test_input{index}.dat", dtype=np.uint8)
    expected = np.fromfile(root / f"ldpc_encoder_test_output{index}.dat", dtype=np.uint8)
    expected[expected == 254] = 0
    message_length = base_length * lifting_size
    codeblock_length = full_length * lifting_size
    minimum = (24 if base_graph is BaseGraph.BG1 else 12) * lifting_size
    lengths = _range_srsran(minimum, codeblock_length)
    for message_index in range(10):
        message = messages[
            message_index * message_length : (message_index + 1) * message_length
        ]
        _record(record_property, "encode_message", message)
        encoded = ldpc.encode(
            backend.xp.asarray(message),
            EncoderConfig(base_graph=base_graph, lifting_size=lifting_size),
        )
        actual = _host(encoded.bits)
        reference = expected[
            message_index * codeblock_length : (message_index + 1) * codeblock_length
        ]
        for length in lengths:
            np.testing.assert_array_equal(actual[:length], reference[:length])


SEGMENTER_CASES = (
    (0, 96, BaseGraph.BG1, 1, 132),
    (1, 600, BaseGraph.BG1, 1, 616),
    (2, 4000, BaseGraph.BG1, 1, 4224),
    (3, 12000, BaseGraph.BG1, 2, 6336),
    (4, 40000, BaseGraph.BG1, 5, 8448),
    (5, 96, BaseGraph.BG2, 1, 200),
    (6, 320, BaseGraph.BG2, 1, 440),
    (7, 600, BaseGraph.BG2, 1, 720),
    (8, 4000, BaseGraph.BG2, 2, 2080),
    (9, 12000, BaseGraph.BG2, 4, 3200),
    (10, 40000, BaseGraph.BG2, 11, 3840),
)


@pytest.mark.parametrize(
    ("index", "tbs", "base_graph", "nof_segments", "segment_length"),
    SEGMENTER_CASES,
)
def test_segmenter_official(
    index: int,
    tbs: int,
    base_graph: BaseGraph,
    nof_segments: int,
    segment_length: int,
    record_property,
) -> None:
    root = VECTOR_ROOT / "segmenter"
    packed = np.fromfile(root / f"ldpc_segmenter_test_input{index}.dat", dtype=np.uint8)
    transport_block = np.unpackbits(packed)
    _record(record_property, "segment_tx_transport", transport_block)
    expected = np.fromfile(root / f"ldpc_segmenter_test_output{index}.dat", dtype=np.uint8)
    config = SegmenterConfig(base_graph=base_graph, nof_ch_symbols=150, modulation="QPSK")
    result = ldpc.segment_tx(transport_block, config)
    actual = np.concatenate([_host(item.bits) for item in result.codeblocks])
    assert len(result.codeblocks) == nof_segments
    assert result.segment_length == segment_length
    np.testing.assert_array_equal(actual, expected)

    llrs = np.clip(np.arange(-127, 173, dtype=np.int16), -120, 120)
    _record(record_property, "segment_rx_llrs", llrs)
    rx = ldpc.segment_rx(backend.xp.asarray(llrs), tbs, config)
    for item in rx:
        metadata = item.metadata
        np.testing.assert_array_equal(
            _host(item.llrs),
            llrs[metadata.cw_offset : metadata.cw_offset + metadata.rm_length],
        )


RATE_CASES = (
    (277, 0, "BPSK", 700, False, 0),
    (554, 1, "QPSK", 700, True, 28),
    (924, 2, "QAM16", 700, False, 28),
    (4620, 3, "QAM64", 700, False, 0),
    (9240, 0, "QAM256", 700, True, 0),
    (208, 1, "QAM16", 700, True, 0),
    (420, 0, "QAM64", 700, False, 12),
    (700, 3, "BPSK", 700, True, 12),
    (3500, 2, "QPSK", 700, True, 0),
    (7000, 1, "BPSK", 700, False, 12),
    (924, 0, "QPSK", 700, False, 0),
    (3500, 0, "QAM16", 700, True, 12),
    (696, 1, "QAM256", 700, False, 12),
    (3500, 1, "BPSK", 700, True, 0),
    (276, 2, "QAM64", 700, True, 28),
    (420, 2, "BPSK", 700, True, 0),
    (9240, 2, "QPSK", 700, False, 28),
    (210, 3, "QPSK", 700, True, 0),
    (552, 3, "QAM16", 700, False, 28),
    (7000, 3, "QAM16", 700, True, 0),
    (924, 1, "QAM64", 700, False, 28),
    (6996, 1, "QAM64", 700, True, 0),
    (272, 2, "QAM256", 700, False, 28),
    (416, 3, "QAM256", 700, True, 0),
    (4616, 0, "QAM256", 700, False, 28),
)


@pytest.mark.parametrize(("index", "case"), tuple(enumerate(RATE_CASES)))
def test_rate_matcher_official(
    index: int,
    case: tuple[int, int, str, int, bool, int],
    record_property,
) -> None:
    rm_length, rv, modulation, nref_value, is_lbrm, filler = case
    root = VECTOR_ROOT / "rate_matcher_dematcher"
    encoded = np.fromfile(root / f"ldpc_rate_matcher_test_input{index}.dat", dtype=np.uint8)
    expected = np.fromfile(root / f"ldpc_rate_matcher_test_output{index}.dat", dtype=np.uint8)
    base_graph = BaseGraph.BG1 if encoded.size % 66 == 0 else BaseGraph.BG2
    lifting_size = encoded.size // (66 if base_graph is BaseGraph.BG1 else 50)
    metadata = CodeBlockMetadata(
        base_graph=base_graph,
        lifting_size=lifting_size,
        rv=rv,
        modulation=modulation,
        nref=nref_value if is_lbrm else 0,
        full_length=encoded.size,
        rm_length=rm_length,
        nof_filler_bits=filler,
    )
    _record(record_property, "rate_match_full", encoded)
    matched = ldpc.rate_match(backend.xp.asarray(encoded), metadata)
    np.testing.assert_array_equal(_host(matched.bits), expected)
    llrs = np.where(expected == 0, 1, -1).astype(np.int16)
    _record(record_property, "rate_dematch_llrs", llrs)
    dematched = ldpc.rate_dematch(backend.xp.asarray(llrs), metadata, new_data=True)
    hard = _host(dematched.llrs)
    hard_bits = np.where(hard == 127, 254, (hard <= 0).astype(np.uint8))
    _record(record_property, "rate_match_rematch", hard_bits)
    rematched = ldpc.rate_match(backend.xp.asarray(hard_bits), metadata)
    np.testing.assert_array_equal(_host(rematched.bits), expected)


@pytest.mark.parametrize(
    ("index", "base_graph", "lifting_size", "base_length", "full_length"),
    _encoder_cases(),
)
def test_decoder_official(
    index: int,
    base_graph: BaseGraph,
    lifting_size: int,
    base_length: int,
    full_length: int,
    record_property,
) -> None:
    root = VECTOR_ROOT / "encoder_decoder"
    messages = np.fromfile(root / f"ldpc_encoder_test_input{index}.dat", dtype=np.uint8)
    codeblocks = np.fromfile(root / f"ldpc_encoder_test_output{index}.dat", dtype=np.uint8)
    messages[messages == 254] = 0
    codeblocks[codeblocks == 254] = 0
    message_length = base_length * lifting_size
    codeblock_length = full_length * lifting_size
    minimum = (24 if base_graph is BaseGraph.BG1 else 12) * lifting_size
    lengths = _range_srsran(minimum, codeblock_length)
    expected_messages = messages.reshape(10, message_length)
    codeblock_messages = codeblocks.reshape(10, codeblock_length)
    config = DecoderConfig(
        base_graph=base_graph,
        lifting_size=lifting_size,
        max_iterations=1,
        min_iterations=0,
        early_termination=False,
    )
    for length in lengths:
        llrs = np.where(codeblock_messages[:, :length] == 0, 10, -10).astype(np.int32)
        for row in llrs:
            _record(record_property, "decode_llrs", row)
        results = ldpc.decode_batch(backend.xp.asarray(llrs), config)
        actual = np.stack([_host(result.bits) for result in results])
        np.testing.assert_array_equal(actual, expected_messages)


@pytest.mark.parametrize(
    ("index", "base_graph", "lifting_size", "base_length", "full_length"),
    _encoder_cases(),
)
def test_decoder_edges_official(
    index: int,
    base_graph: BaseGraph,
    lifting_size: int,
    base_length: int,
    full_length: int,
    record_property,
) -> None:
    del index
    maximum = full_length * lifting_size
    minimum = (24 if base_graph is BaseGraph.BG1 else 12) * lifting_size
    almost_zero = np.zeros(maximum, dtype=np.int32)
    for bit_index in range(minimum + 2, maximum, 3):
        almost_zero[bit_index] = 1 if bit_index % 2 == 0 else -1
    inputs = np.stack([np.zeros(maximum, dtype=np.int32), almost_zero])
    _record(record_property, "decode_zero_llr", inputs[0])
    _record(record_property, "decode_minuscule_llr", inputs[1])
    results = ldpc.decode_batch(
        backend.xp.asarray(inputs),
        DecoderConfig(
            base_graph=base_graph,
            lifting_size=lifting_size,
            max_iterations=1,
            min_iterations=0,
            early_termination=False,
        ),
    )
    ones = np.ones(base_length * lifting_size, dtype=np.uint8)
    for result in results:
        np.testing.assert_array_equal(_host(result.bits), ones)
    assert results[0].success is False
