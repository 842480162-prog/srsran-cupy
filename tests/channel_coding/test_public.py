from srsran_cupy import channel_coding as coding
from srsran_cupy.common import backend


def test_default_backend_and_batch():
    xp = backend.xp
    bits = (xp.arange(40) % 2).astype(xp.uint8).reshape((2, 20))
    for kind in ("CRC16", "CRC24A", "CRC24B"):
        word = coding.crc_append(bits, kind)
        assert isinstance(word, xp.ndarray) and word.dtype == xp.uint8
        assert word.shape == (2, 36 if kind == "CRC16" else 44)
        assert bool(coding.crc_check(word, kind).all())
    encoded = coding.uci_encode(bits, 312, 2)
    assert isinstance(encoded, xp.ndarray) and encoded.shape == (2, 312)
    assert encoded.dtype == xp.uint8
    llrs = xp.where(encoded == 0, 100, -100).astype(xp.int8)
    decoded, valid = coding.uci_decode(llrs, 20, 2)
    assert isinstance(valid, xp.ndarray) and valid.shape == (2,) and bool(valid.all())
    xp.testing.assert_array_equal(decoded, bits)
