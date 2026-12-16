"""Pass the actual segmented word, including its MSB-first CRC, to public coding."""
import pytest

from srsran_cupy.channel_coding import crc_check, ldpc
from srsran_cupy.common.backend import xp


@pytest.mark.integration
@pytest.mark.parametrize("size,graph,kind,order", [(600, 2, "CRC16", 16), (4096, 1, "CRC24A", 24)])
def test_ldpc_segment_crc(size, graph, kind, order):
    tb = (((xp.arange(size) * 13 + 7) % 29) < 11).astype(xp.uint8)
    cfg = ldpc.SegmenterConfig(ldpc.BaseGraph(graph), nof_ch_symbols=size * 3, modulation="QPSK")
    result = ldpc.segment_tx(tb, cfg)
    assert len(result.codeblocks) == 1
    block = result.codeblocks[0]
    assert isinstance(block.bits, xp.ndarray) and block.bits.dtype == xp.uint8
    assert block.bits.shape == (size + order + block.metadata.nof_filler_bits,)
    xp.testing.assert_array_equal(block.bits[:size], tb)
    assert bool(crc_check(block.bits[:size + order], kind))


@pytest.mark.integration
def test_ldpc_multiblock_crc_and_filler():
    tb = (((xp.arange(9000) * 7) % 31) < 16).astype(xp.uint8)
    cfg = ldpc.SegmenterConfig(ldpc.BaseGraph.BG1, nof_ch_symbols=12000, modulation="QPSK")
    blocks = ldpc.segment_tx(tb, cfg).codeblocks
    assert len(blocks) == 2
    payloads = []
    for block in blocks:
        assert isinstance(block.bits, xp.ndarray) and block.bits.dtype == xp.uint8
        filler = block.metadata.nof_filler_bits
        assert filler > 0 and ldpc.FILLER_BIT == 254
        xp.testing.assert_array_equal(block.bits[-filler:], xp.full(filler, 254, dtype=xp.uint8))
        word = block.bits[:-filler]
        assert bool(crc_check(word, "CRC24B"))
        payloads.append(word[:-24])
    transport = xp.concatenate(payloads)
    xp.testing.assert_array_equal(transport[:-24], tb)
    assert bool(crc_check(transport, "CRC24A"))
