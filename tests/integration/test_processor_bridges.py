"""Check the public implementations used by the shared-channel processors."""
import pytest

from srsran_cupy import channel_coding, sequences
from srsran_cupy.channel_processors import _coding, modem
from srsran_cupy.common.backend import xp


@pytest.mark.integration
@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_processor_gold_and_crc():
    assert modem._public_gold_bits is sequences.gold_bits
    assert _coding._public_crc_bits is channel_coding.crc_bits
    bits = modem.gold_bits(42, 128)
    xp.testing.assert_array_equal(bits, sequences.gold_bits(42, 128))
    for kind in ("16", "24A", "24B"):
        word = _coding.append_crc(bits, kind)
        assert isinstance(word, xp.ndarray) and word.dtype == xp.uint8
        assert bool(channel_coding.crc_check(word, "CRC" + kind))


@pytest.mark.integration
def test_processor_short_uci_matches_public_encoder():
    from srsran_cupy.channel_processors._ul_uci_short import decode_short

    for size in range(2, 12):
        # Recover all two-bit hypotheses and exercise both ends of each longer word.
        for value in (0, 1, 1 << (size - 1), (1 << size) - 1):
            bits = xp.asarray([(value >> i) & 1 for i in range(size)], dtype=xp.uint8)
            word = channel_coding.short_block_encode(bits, 6 if size == 2 else 32, qm=2)
            llr = xp.where(word == 0, 120, -120).astype(xp.int8)
            decoded, valid, _ = decode_short(llr, size, 2)
            assert valid and isinstance(decoded, xp.ndarray) and decoded.dtype == xp.uint8
            xp.testing.assert_array_equal(decoded, bits)
