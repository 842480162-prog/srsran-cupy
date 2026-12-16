from __future__ import annotations

import math

import numpy as np
import pytest

from srsran_cupy.common.backend import to_host
from srsran_cupy.common.backend import xp as cp

from srsran_cupy.modulation import (
    BitBuffer,
    DemodulationMapper,
    Descrambler,
    GoldSequenceGenerator,
    ModulationMapper,
    ModulationScheme,
    Scrambler,
    compute_pbch_c_init,
    compute_pbch_offset,
    compute_pdcch_c_init,
    compute_pdsch_c_init,
    compute_pucch_c_init,
    compute_pusch_c_init,
    descramble_soft_reference,
    gold_sequence_reference,
    hard_decision,
    scramble_reference,
)


def independent_ts38211_gold(c_init: int, length: int, offset: int = 0) -> np.ndarray:
    if length == 0:
        return np.empty(0, dtype=np.uint8)
    nc = 1600
    total = nc + offset + length
    x1 = np.zeros(total + 31, dtype=np.uint8)
    x2 = np.zeros(total + 31, dtype=np.uint8)
    x1[0] = 1
    masked = c_init & 0x7FFFFFFF
    for idx in range(31):
        x2[idx] = (masked >> idx) & 1
    for n in range(total):
        x1[n + 31] = (x1[n + 3] ^ x1[n]) & 1
        x2[n + 31] = (x2[n + 3] ^ x2[n + 2] ^ x2[n + 1] ^ x2[n]) & 1
    start = nc + offset
    return (x1[start : start + length] ^ x2[start : start + length]).astype(np.uint8)


@pytest.mark.parametrize(
    "c_init",
    [
        0,
        1,
        0x7FFFFFFF,
        0x12345678,
        compute_pdsch_c_init(rnti=4660, q=0, n_id=503),
        compute_pdsch_c_init(rnti=65535, q=1, n_id=1007),
        compute_pusch_c_init(rnti=12345, n_id=42),
        compute_pdcch_c_init(n_rnti=4321, n_id=9876),
        compute_pucch_c_init(rnti=2222, n_id=100),
        compute_pbch_c_init(phys_cell_id=503),
    ],
)
@pytest.mark.parametrize("offset", [0, 1, 2, 3, 5, 7, 123, 864, 4097])
@pytest.mark.parametrize("length", [1, 7, 13, 31, 32, 33, 255, 512, 768])
def test_gold_sequence_generator_matches_independent_ts38211(
    c_init: int,
    offset: int,
    length: int,
    gold_generator: GoldSequenceGenerator,
) -> None:
    expected = independent_ts38211_gold(c_init=c_init, length=length, offset=offset)
    ref_module = gold_sequence_reference(c_init=c_init, length=length, offset=offset)
    assert np.array_equal(ref_module, expected)

    gpu_bits = gold_generator.generate_bits(c_init=c_init, length=length, offset=offset)
    assert gpu_bits.dtype == cp.uint8
    assert np.array_equal(to_host(gpu_bits), expected)

    gpu_packed = gold_generator.generate_packed(c_init=c_init, length_bits=length, offset=offset)
    assert gpu_packed.length_bits == length
    assert np.array_equal(to_host(gpu_packed.to_unpacked()), expected)
    if length % 8 != 0:
        tail_mask = (1 << (8 - (length % 8))) - 1
        assert int(to_host(gpu_packed.to_packed_aligned())[-1] & tail_mask) == 0


@pytest.mark.parametrize("length", [0, 10003, 65537])
def test_gold_sequence_generator_large_and_empty_lengths(
    length: int,
    gold_generator: GoldSequenceGenerator,
) -> None:
    c_init = 0x5A3C1E7F
    offset = 864
    gpu_bits = gold_generator.generate_bits(c_init=c_init, length=length, offset=offset)
    ref_bits = gold_sequence_reference(c_init=c_init, length=length, offset=offset)
    assert np.array_equal(to_host(gpu_bits), ref_bits)

    if length > 0:
        check_len = min(length, 4096)
        independent_head = independent_ts38211_gold(c_init=c_init, length=check_len, offset=offset)
        assert np.array_equal(to_host(gpu_bits[:check_len]), independent_head)


def test_nr_channel_c_init_helpers() -> None:
    assert compute_pdsch_c_init(rnti=0x1234, q=1, n_id=0x155) == (
        ((0x1234 & 0xFFFF) << 15) + (1 << 14) + (0x155 & 0x3FF)
    )
    assert compute_pusch_c_init(rnti=0x2345, n_id=0x2AA) == (
        ((0x2345 & 0xFFFF) << 15) + (0x2AA & 0x3FF)
    )
    assert compute_pdcch_c_init(n_rnti=0x3456, n_id=0x789A) == (
        (((0x3456 & 0xFFFF) << 16) + (0x789A & 0xFFFF)) & 0x7FFFFFFF
    )
    assert compute_pucch_c_init(rnti=0x0456, n_id=0x0FF) == (
        ((0x0456 & 0xFFFF) << 15) + (0x0FF & 0x3FF)
    )
    assert compute_pbch_c_init(phys_cell_id=503) == 503
    assert compute_pbch_offset(ssb_idx=5, m_bit=864) == 5 * 864
    assert compute_pbch_offset(ssb_idx=11, m_bit=864) == (11 & 0x7) * 864


@pytest.mark.parametrize("offset", [0, 3, 7, 123])
@pytest.mark.parametrize("length", [1, 7, 13, 255, 1003])
def test_scrambler_and_descrambler_unpacked_packed_and_soft(
    offset: int,
    length: int,
    gold_generator: GoldSequenceGenerator,
    scrambler: Scrambler,
    descrambler: Descrambler,
) -> None:
    rng = np.random.default_rng(offset * 10000 + length + 42)
    c_init = int(rng.integers(0, 0x7FFFFFFF))
    bits_cpu = rng.integers(0, 2, size=length, dtype=np.uint8)
    bits_gpu = cp.asarray(bits_cpu)

    scrambled_gpu = scrambler.scramble_bits(bits_gpu, c_init=c_init, offset=offset)
    expected_scrambled = scramble_reference(bits_cpu, c_init=c_init, offset=offset)
    assert np.array_equal(to_host(scrambled_gpu), expected_scrambled)

    restored_gpu = descrambler.descramble_bits(scrambled_gpu, c_init=c_init, offset=offset)
    assert np.array_equal(to_host(restored_gpu), bits_cpu)

    involution_gpu = scrambler.scramble_bits(scrambled_gpu, c_init=c_init, offset=offset)
    assert np.array_equal(to_host(involution_gpu), bits_cpu)

    prefix_bits = rng.integers(0, 2, size=5, dtype=np.uint8)
    padded_buf = BitBuffer.from_unpacked(cp.asarray(np.concatenate([prefix_bits, bits_cpu])))
    sliced_buf = padded_buf.slice(5, length)

    packed_scrambled = scrambler.scramble_packed(sliced_buf, c_init=c_init, offset=offset)
    assert packed_scrambled.length_bits == length
    assert np.array_equal(to_host(packed_scrambled.to_unpacked()), expected_scrambled)
    if length % 8 != 0:
        tail_mask = (1 << (8 - (length % 8))) - 1
        assert int(to_host(packed_scrambled.to_packed_aligned())[-1] & tail_mask) == 0

    packed_restored = descrambler.descramble_packed(packed_scrambled, c_init=c_init, offset=offset)
    assert packed_restored.equals(sliced_buf)

    soft_cpu = rng.integers(-120, 121, size=length, dtype=np.int8)
    soft_cpu[0] = np.int8(127)
    if length > 1:
        soft_cpu[1] = np.int8(-127)
    if length > 2:
        soft_cpu[2] = np.int8(0)
    soft_gpu = cp.asarray(soft_cpu)

    descrambled_soft = descrambler.descramble_soft(soft_gpu, c_init=c_init, offset=offset)
    expected_soft = descramble_soft_reference(soft_cpu, c_init=c_init, offset=offset)
    assert descrambled_soft.dtype == cp.int8
    assert np.array_equal(to_host(descrambled_soft), expected_soft)

    soft_involution = descrambler.descramble_soft(descrambled_soft, c_init=c_init, offset=offset)
    assert np.array_equal(to_host(soft_involution), soft_cpu)

    external_seq = gold_generator.generate_bits(c_init=c_init, length=length, offset=offset)
    ext_scrambled = scrambler.scramble_bits(bits_gpu, sequence=external_seq)
    ext_packed = scrambler.scramble_packed(sliced_buf, sequence=external_seq)
    ext_soft = descrambler.descramble_soft(soft_gpu, sequence=external_seq)
    ext_bits = descrambler.descramble_bits(ext_scrambled, sequence=external_seq)
    ext_packed_back = descrambler.descramble_packed(ext_packed, sequence=external_seq)

    assert np.array_equal(to_host(ext_scrambled), expected_scrambled)
    assert np.array_equal(to_host(ext_packed.to_unpacked()), expected_scrambled)
    assert np.array_equal(to_host(ext_soft), expected_soft)
    assert np.array_equal(to_host(ext_bits), bits_cpu)
    assert ext_packed_back.equals(sliced_buf)


def test_soft_descramble_int8_min_overflow_and_infinity_preservation(
    gold_generator: GoldSequenceGenerator,
    descrambler: Descrambler,
) -> None:
    soft_edge = cp.asarray([-128, -127, -120, 0, 120, 127, -128, -127, 127], dtype=cp.int8)
    seq_all_ones = cp.ones(soft_edge.size, dtype=cp.uint8)
    seq_all_zeros = cp.zeros(soft_edge.size, dtype=cp.uint8)

    flipped = to_host(descrambler.descramble_soft(soft_edge, sequence=seq_all_ones))
    assert flipped.tolist() == [127, 127, 120, 0, -120, -127, 127, 127, -127]

    unchanged = to_host(descrambler.descramble_soft(soft_edge, sequence=seq_all_zeros))
    assert unchanged.tolist() == [-127, -127, -120, 0, 120, 127, -127, -127, 127]

    c_init = 1337
    gen_seq = to_host(gold_generator.generate_bits(c_init=c_init, length=soft_edge.size))
    direct_out = to_host(gold_generator.apply_xor_soft(soft_edge, c_init=c_init))
    clamped = np.maximum(to_host(soft_edge).astype(np.int16), -127)
    expected = np.where(gen_seq == 1, -clamped, clamped).astype(np.int8)
    assert np.array_equal(direct_out, expected)


@pytest.mark.parametrize("scheme", list(ModulationScheme))
def test_closed_loop_noiseless_chain_all_schemes(
    scheme: ModulationScheme,
    scrambler: Scrambler,
    descrambler: Descrambler,
    modulation_mapper: ModulationMapper,
    demodulation_mapper: DemodulationMapper,
) -> None:
    rng = np.random.default_rng(7000 + int(scheme))
    nsymbols = 1024
    nbits = nsymbols * scheme.bits_per_symbol
    c_init = compute_pdsch_c_init(rnti=4096 + int(scheme), q=0, n_id=101)
    offset = 17

    tx_bits = cp.asarray(rng.integers(0, 2, size=nbits, dtype=np.uint8))
    scrambled = scrambler.scramble_bits(tx_bits, c_init=c_init, offset=offset)
    symbols = modulation_mapper.modulate(scrambled, scheme)
    noise_vars = cp.full(nsymbols, 1e-4, dtype=cp.float32)
    rx_soft = demodulation_mapper.demodulate_soft(symbols, noise_vars, scheme)
    descrambled_soft = descrambler.descramble_soft(rx_soft, c_init=c_init, offset=offset)
    rx_hard = hard_decision(descrambled_soft, packed=False)
    assert int(cp.sum(rx_hard.bits != tx_bits).item()) == 0

    tx_buf = BitBuffer.from_unpacked(tx_bits)
    scrambled_buf = scrambler.scramble_packed(tx_buf, c_init=c_init, offset=offset)
    symbols_buf = modulation_mapper.modulate(scrambled_buf, scheme)
    rx_soft_buf = demodulation_mapper.demodulate_soft(symbols_buf, noise_vars, scheme)
    descrambled_soft_buf = descrambler.descramble_soft(rx_soft_buf, c_init=c_init, offset=offset)
    rx_hard_packed = hard_decision(descrambled_soft_buf, packed=True)
    rx_buf = BitBuffer(rx_hard_packed.bits, length_bits=nbits, bit_offset=0)
    assert rx_buf.equals(tx_buf)


@pytest.mark.parametrize(
    "scheme,snr_points_db",
    [
        (ModulationScheme.PI_2_BPSK, [-2.0, 2.0, 6.0]),
        (ModulationScheme.BPSK, [-2.0, 2.0, 6.0]),
        (ModulationScheme.QPSK, [0.0, 4.0, 8.0]),
        (ModulationScheme.QAM16, [4.0, 10.0, 16.0]),
        (ModulationScheme.QAM64, [8.0, 14.0, 20.0]),
        (ModulationScheme.QAM256, [12.0, 18.0, 26.0]),
    ],
)
def test_closed_loop_awgn_ber_monotonic_all_schemes(
    scheme: ModulationScheme,
    snr_points_db: list[float],
    scrambler: Scrambler,
    descrambler: Descrambler,
    modulation_mapper: ModulationMapper,
    demodulation_mapper: DemodulationMapper,
) -> None:
    rng = np.random.default_rng(8000 + int(scheme))
    nsymbols = 16384
    nbits = nsymbols * scheme.bits_per_symbol
    c_init = compute_pdsch_c_init(rnti=9001, q=0, n_id=202)

    tx_bits = cp.asarray(rng.integers(0, 2, size=nbits, dtype=np.uint8))
    scrambled = scrambler.scramble_bits(tx_bits, c_init=c_init)
    tx_symbols = modulation_mapper.modulate(scrambled, scheme)

    bers: list[float] = []
    for snr_db in snr_points_db:
        noise_var = 10.0 ** (-snr_db / 10.0)
        sigma = math.sqrt(noise_var / 2.0)
        noise = cp.asarray(
            (
                rng.normal(0.0, sigma, size=nsymbols)
                + 1j * rng.normal(0.0, sigma, size=nsymbols)
            ).astype(np.complex64)
        )
        rx_symbols = tx_symbols + noise
        noise_vars = cp.full(nsymbols, noise_var, dtype=cp.float32)
        rx_soft = demodulation_mapper.demodulate_soft(rx_symbols, noise_vars, scheme)
        descrambled_soft = descrambler.descramble_soft(rx_soft, c_init=c_init)
        rx_bits = hard_decision(descrambled_soft, packed=False).bits
        ber = float(cp.mean(rx_bits != tx_bits).item())
        bers.append(ber)

    assert bers[0] > bers[1] > bers[2]


def test_closed_loop_qpsk_ber_matches_theoretical_erfc(
    scrambler: Scrambler,
    descrambler: Descrambler,
    modulation_mapper: ModulationMapper,
    demodulation_mapper: DemodulationMapper,
) -> None:
    rng = np.random.default_rng(20260508)
    nsymbols = 100000
    nbits = nsymbols * ModulationScheme.QPSK.bits_per_symbol
    c_init = compute_pdsch_c_init(rnti=1234, q=0, n_id=503)

    tx_bits = cp.asarray(rng.integers(0, 2, size=nbits, dtype=np.uint8))
    scrambled = scrambler.scramble_bits(tx_bits, c_init=c_init)
    tx_symbols = modulation_mapper.modulate(scrambled, ModulationScheme.QPSK)

    for es_n0_db in [2.0, 5.0, 8.0]:
        es_n0_lin = 10.0 ** (es_n0_db / 10.0)
        noise_var = 1.0 / es_n0_lin
        sigma = math.sqrt(noise_var / 2.0)
        noise = cp.asarray(
            (
                rng.normal(0.0, sigma, size=nsymbols)
                + 1j * rng.normal(0.0, sigma, size=nsymbols)
            ).astype(np.complex64)
        )
        rx_symbols = tx_symbols + noise
        noise_vars = cp.full(nsymbols, noise_var, dtype=cp.float32)
        rx_soft = demodulation_mapper.demodulate_soft(rx_symbols, noise_vars, ModulationScheme.QPSK)
        descrambled_soft = descrambler.descramble_soft(rx_soft, c_init=c_init)
        rx_bits = hard_decision(descrambled_soft, packed=False).bits
        sim_ber = float(cp.mean(rx_bits != tx_bits).item())
        theory_ber = 0.5 * math.erfc(math.sqrt(es_n0_lin / 2.0))
        rel_err = abs(sim_ber - theory_ber) / max(theory_ber, 1e-6)
        assert rel_err < 0.08
