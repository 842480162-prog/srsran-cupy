"""Run with SRSRAN_CUPY_BACKEND=cupy or numpy and unittest discovery."""

import hashlib
import pytest
import json
from srsran_cupy.common import backend
import re
import tarfile
import unittest
from pathlib import Path

import numpy as np

from srsran_cupy.channel_coding import (
    crc_append,
    crc_check,
    crc_remainder,
    short_block_detect,
    short_block_encode,
    polar_allocate,
    polar_decode,
    polar_decode_allocated,
    polar_deallocate,
    polar_encode_allocated,
    polar_interleave,
    polar_rate_dematch,
    polar_rate_match,
    uci_decode,
    uci_encode,
)
from srsran_cupy.channel_coding.polar import _sets


VECTORS = Path(__file__).resolve().parents[1] / "vectors" / "channel_coding"
XP = backend.xp
pytestmark = pytest.mark.vectors
MODULATION = dict(PI_2_BPSK=1, BPSK=1, QPSK=2, QAM16=4, QAM64=6, QAM256=8)


def host(array):
    return array if XP is np else XP.asnumpy(array)


def short_cases(name, input_dtype):
    header = (VECTORS / f"{name}_test_data.h").read_text(encoding="utf-8")
    cases = re.findall(
        r'\{(\d+),\s*(\d+),\s*(\d+),\s*modulation_scheme::(\w+),'
        r'\s*\{"test_data/([^"]+)"\},\s*\{"test_data/([^"]+)"\}\}', header
    )
    if len(cases) != 19:
        raise ValueError(f"Expected 19 official cases for {name}, found {len(cases)}")
    with tarfile.open(VECTORS / f"{name}_test_data.tar.gz", "r:gz") as archive:
        for count, size, length, mod, source, target in cases:
            with archive.extractfile(f"./{source}") as stream:
                values = np.frombuffer(stream.read(), dtype=input_dtype).reshape(int(count), -1)
            with archive.extractfile(f"./{target}") as stream:
                expected = np.frombuffer(stream.read(), dtype=np.uint8).reshape(int(count), -1)
            yield source, int(size), int(length), MODULATION[mod], values, expected


def polynomial_division(bits, polynomial):
    """Independent GF(2) long division of the complete message polynomial."""
    payload = 0
    for bit in bits:
        payload = (payload << 1) | int(bit)
    degree = polynomial.bit_length() - 1
    remainder = payload << degree
    while remainder.bit_length() > degree:
        remainder ^= polynomial << (remainder.bit_length() - degree - 1)
    return remainder


def uci_cases():
    header = (VECTORS / "uci_decoder_test_data.h").read_text(encoding="utf-8")
    cases = re.findall(
        r'\{(\d+),\s*(\d+),\s*\{modulation_scheme::(\w+)\},'
        r'\s*\{"test_data/([^"]+)"\},\s*\{"test_data/([^"]+)"\}\}',
        header,
    )
    if len(cases) != 160:
        raise ValueError(f"Expected 160 official UCI decoder cases, found {len(cases)}")
    with tarfile.open(VECTORS / "uci_decoder_test_data.tar.gz", "r:gz") as archive:
        for payload, rate, mod, expected_path, input_path in cases:
            with archive.extractfile(f"./{input_path}") as stream:
                llr = np.frombuffer(stream.read(), dtype=np.int8).copy()
            with archive.extractfile(f"./{expected_path}") as stream:
                expected = np.frombuffer(stream.read(), dtype=np.uint8).copy()
            yield input_path, int(payload), int(rate), MODULATION[mod], llr, expected


class UpstreamVectors(unittest.TestCase):
    @pytest.fixture(autouse=True)
    def _audit(self, request):
        self._properties = request.node.user_properties

    def _record(self, data):
        array = np.ascontiguousarray(data)
        if hasattr(self, "_properties"):
            self._properties.append(("input", dict(method=self._testMethodName,
                dtype=array.dtype.str, shape=list(array.shape),
                sha256=hashlib.sha256(array.tobytes()).hexdigest())))


    def test_cpp_polar_stages(self):
        reference = json.loads((VECTORS / "polar_release_25_10.json").read_text(encoding="utf-8"))
        self.assertEqual(reference["version"], "release_25_10")
        self.assertEqual(len(reference["cases"]), 18)
        for case in reference["cases"]:
            k, e, n_max, ibil = (case[name] for name in ("k", "e", "n_max", "ibil"))
            with self.subTest(k=k, e=e, n_max=n_max, noiseless=case["noiseless"]):
                n, information, parity = _sets(k, e, n_max)
                self.assertEqual(n, len(case["allocated"]))
                self.assertEqual(sorted(information), case["information"])
                self.assertEqual(parity, case["parity"])
                self._record(case["message"])
                allocated = polar_allocate(case["message"], k, e, n_max=n_max, xp=XP)
                np.testing.assert_array_equal(host(allocated), case["allocated"])
                encoded = polar_encode_allocated(case["allocated"], xp=XP)
                np.testing.assert_array_equal(host(encoded), case["encoded"])
                actual = polar_rate_match(case["encoded"], k, e, n_max=n_max, ibil=ibil, xp=XP)
                np.testing.assert_array_equal(host(actual), case["transmitted"])
                actual = polar_rate_dematch(case["llr"], k, e, n_max=n_max, ibil=ibil, xp=XP)
                np.testing.assert_array_equal(host(actual), case["recovered"])
                actual = polar_decode_allocated(case["recovered"], xp=XP, information=information)
                np.testing.assert_array_equal(host(actual), case["decoded"])
                actual = polar_deallocate(case["decoded"], k, e, n_max=n_max, xp=XP)
                np.testing.assert_array_equal(host(actual), case["deallocated"])
                actual = polar_decode(case["llr"], k, e, n_max=n_max, ibil=ibil, xp=XP)
                np.testing.assert_array_equal(host(actual), case["deallocated"])

    def test_cpp_uci_encoder_and_crc_failure(self):
        reference = json.loads((VECTORS / "polar_release_25_10.json").read_text(encoding="utf-8"))
        self.assertEqual(len(reference["uci_cases"]), 8)
        for case in reference["uci_cases"]:
            a, e = case["payload_length"], case["e"]
            with self.subTest(payload=a, e=e, blocks=case["blocks"]):
                self._record(case["payload"])
                encoded = uci_encode(case["payload"], e, xp=XP)
                np.testing.assert_array_equal(host(encoded), case["transmitted"])
                bits = XP.asarray([case["transmitted"], case["bad_crc"]], dtype=XP.int16)
                llr = ((1 - 2 * bits) * 100).astype(XP.int8)
                decoded, valid = uci_decode(llr, a, xp=XP)
                np.testing.assert_array_equal(host(decoded), [case["payload"]] * 2)
                np.testing.assert_array_equal(host(valid), [True, False])

    def test_crc_all_polynomials(self):
        source = (VECTORS / "crc_calculator_test.cpp").read_text(encoding="utf-8")
        polynomials = {
            kind: int(value, 16)
            for kind, value in re.findall(
                r"test_crc_bit\(\*factory, N, crc_generator_poly::(\w+), (0[xX][\da-fA-F]+),",
                source,
            )
        }
        self.assertEqual(len(polynomials), 6)
        rng = np.random.default_rng(25)
        for kind, poly in polynomials.items():
            for length in (0, 1, 6, 7, 8, 9, 19, 24, 31, 257, 1023):
                with self.subTest(kind=kind, length=length):
                    bits = rng.integers(0, 2, (12, length), dtype=np.uint8)
                    self._record(bits)
                    expected = [polynomial_division(word, poly) for word in bits]
                    np.testing.assert_array_equal(host(crc_remainder(bits, kind, xp=XP)), expected)
                    codeword = crc_append(bits, kind, xp=XP)
                    self.assertTrue(host(crc_check(codeword, kind, xp=XP)).all())
                    for position in (0, -1):
                        corrupt = codeword.copy()
                        corrupt[:, position] ^= XP.uint8(1)
                        self.assertFalse(host(crc_check(corrupt, kind, xp=XP)).any())

    def test_short_encoder(self):
        for name, size, length, qm, bits, expected in short_cases("short_block_encoder", np.uint8):
            with self.subTest(file=name):
                self.assertEqual(bits.shape[-1], size)
                self.assertEqual(expected.shape[-1], length)
                self._record(bits)
                result = short_block_encode(bits, length, qm, xp=XP)
                np.testing.assert_array_equal(host(result), expected)

    def test_short_detector(self):
        for name, size, length, qm, llr, expected in short_cases("short_block_detector", np.int8):
            with self.subTest(file=name):
                self.assertEqual(llr.shape[-1], length)
                self.assertEqual(expected.shape[-1], size)
                self._record(llr)
                result, valid = short_block_detect(llr, size, qm, xp=XP)
                self.assertTrue(host(valid).all())
                np.testing.assert_array_equal(host(result), expected)
                result, valid = short_block_detect(np.zeros_like(llr), size, qm, xp=XP)
                self.assertFalse(host(valid).any())
                np.testing.assert_array_equal(host(result), np.ones_like(expected))

    def test_uci_decoder(self):
        for name, payload_length, rate_length, qm, llr, expected in uci_cases():
            with self.subTest(file=name):
                self.assertEqual(llr.size, rate_length)
                self.assertEqual(expected.size, payload_length)
                self._record(llr)
                result, valid = uci_decode(llr, payload_length, qm, xp=XP)
                self.assertTrue(bool(host(valid)))
                np.testing.assert_array_equal(host(result), expected)

    def test_uci_encoder_decoder_roundtrips(self):
        cases = (
            (1, 10),
            (11, 58),
            (12, 180),
            (19, 250),
            (20, 312),
            (37, 512),
            (360, 1200),
            (1013, 3000),
        )
        rng = np.random.default_rng(46)
        for payload_length, rate_length in cases:
            for qm in (1, 2, 4):
                with self.subTest(payload=payload_length, rate=rate_length, qm=qm):
                    payload = rng.integers(0, 2, (2, payload_length), dtype=np.uint8)
                    self._record(payload)
                    encoded = uci_encode(payload, rate_length, qm, xp=XP)
                    if payload_length <= 11:
                        encoded = XP.where(
                            encoded == 254,
                            XP.uint8(1),
                            XP.where(encoded == 255, XP.uint8(0), encoded),
                        )
                    llr = ((1 - 2 * encoded.astype(XP.int16)) * 100).astype(XP.int8)
                    recovered, valid = uci_decode(llr, payload_length, qm, xp=XP)
                    self.assertTrue(host(valid).all())
                    np.testing.assert_array_equal(host(recovered), payload)
                    if payload_length >= 12:
                        corrupted = -llr
                        _, crc_valid = uci_decode(corrupted, payload_length, qm, xp=XP)
                        self.assertFalse(host(crc_valid).any())

    def test_polar_interleaver_gold_and_roundtrips(self):
        source = (VECTORS / "polar_interleaver_test.cpp").read_text(encoding="utf-8")
        cases = re.findall(r'\{(\d+),\s*\{([^{}]+)\}\}', source)
        self.assertEqual([int(length) for length, _ in cases], list(range(24, 164)))
        for length, contents in cases:
            length = int(length)
            expected = [int(value) for value in contents.strip().rstrip(",").split(",")]
            with self.subTest(length=length):
                self.assertEqual(len(expected), length)
                self._record(np.arange(length, dtype=np.uint8))
                actual = host(polar_interleave(np.arange(length, dtype=np.uint8), xp=XP))
                np.testing.assert_array_equal(actual, expected)
                restored = host(polar_interleave(actual, inverse=True, xp=XP))
                np.testing.assert_array_equal(restored, np.arange(length, dtype=np.uint8))

    def test_polar_rate_matching_modes_and_roundtrip(self):
        configurations = (
            (56, 512, 9),  # N equals E.
            (20, 280, 10),  # Repetition.
            (18, 45, 10),  # Puncturing.
            (18, 38, 10),  # Shortening.
        )
        rng = np.random.default_rng(47)
        for k, e, n_max in configurations:
            with self.subTest(k=k, e=e, n_max=n_max):
                messages = rng.integers(0, 2, (2, k), dtype=np.uint8)
                self._record(messages)
                allocated = polar_allocate(messages, k, e, n_max=n_max, xp=XP)
                encoded = polar_encode_allocated(allocated, xp=XP)
                transmitted = polar_rate_match(encoded, k, e, n_max=n_max, ibil=n_max == 10, xp=XP)
                llr = ((1 - 2 * transmitted.astype(XP.int16)) * 100).astype(XP.int8)
                decoded = polar_decode(llr, k, e, n_max=n_max, ibil=n_max == 10, xp=XP)
                np.testing.assert_array_equal(host(decoded), messages)
                recovered = host(polar_rate_dematch(llr, k, e, n_max=n_max, ibil=n_max == 10, xp=XP))
                self.assertEqual(recovered.shape, (2, encoded.shape[-1]))


if __name__ == "__main__":
    unittest.main()
