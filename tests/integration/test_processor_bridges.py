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
