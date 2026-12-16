"""CuPy implementation of the LDPC submodule.

Static lifting tables are generated from srsRAN release_25_10. Per-call bit,
LLR and decoder arithmetic runs on the CuPy-selected device; small metadata
values stay on the host as allowed by RFC 0001.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any

import numpy as np

from ...common.backend import GPU, xp as cp
from ..crc import crc_bits as public_crc_bits
from ._errors import ContractError
from ._tables import base_graph_rows, lifting_index
from ._types import (
    FILLER_BIT,
    LLR_FINITE_MAX,
    LLR_INFINITY,
    VALID_LIFTING_SIZES,
    BaseGraph,
    CodeBlockMetadata,
    DecodeResult,
    DecoderConfig,
    DematchedCodeBlock,
    EncodedCodeBlock,
    EncoderConfig,
    RateMatchedCodeBlock,
    RxCodeBlock,
    SegmenterConfig,
    SegmentationResult,
    TransmitCodeBlock,
)

_BG_PARAMETERS = {
    BaseGraph.BG1: {"K": 22, "M": 46, "N_full": 68, "N_short": 66},
    BaseGraph.BG2: {"K": 10, "M": 42, "N_full": 52, "N_short": 50},
}
_RV_SHIFT_FACTOR = {
    BaseGraph.BG1: (0, 17, 33, 56),
    BaseGraph.BG2: (0, 13, 25, 43),
}
@dataclass(frozen=True, slots=True)
class _CupyGraph:
    matrix: Any
    row_nodes: tuple[Any, ...]
    row_shifts: tuple[Any, ...]
    row_nodes_host: tuple[np.ndarray, ...]
    row_shifts_host: tuple[np.ndarray, ...]


def _compute_tb_crc_bits(tbs: int) -> int:
    return 16 if tbs <= 3824 else 24


def _compute_nof_codeblocks(tbs: int, base_graph: BaseGraph) -> int:
    total = tbs + _compute_tb_crc_bits(tbs)
    maximum = 8448 if base_graph is BaseGraph.BG1 else 3840
    return 1 if total <= maximum else ceil(total / (maximum - 24))


def _compute_lifting_size(tbs: int, base_graph: BaseGraph, nof_segments: int) -> int:
    total = tbs + _compute_tb_crc_bits(tbs)
    reference_length = 22
    if base_graph is BaseGraph.BG2:
        if total > 640:
            reference_length = 10
        elif total > 560:
            reference_length = 9
        elif total > 192:
            reference_length = 8
        else:
            reference_length = 6
    total_reference = reference_length * nof_segments
    output_length = total + (24 * nof_segments if nof_segments > 1 else 0)
    for lifting_size in VALID_LIFTING_SIZES:
        if lifting_size * total_reference >= output_length:
            return lifting_size
    raise ContractError(f"no lifting size for TBS={tbs}, BG={base_graph.name}")


def _metadata(
    base_graph: BaseGraph,
    lifting_size: int,
    config: SegmenterConfig,
    cw_length: int,
    rm_length: int,
    cw_offset: int,
    nof_filler_bits: int,
    nof_crc_bits: int,
) -> CodeBlockMetadata:
    return CodeBlockMetadata(
        base_graph=base_graph,
        lifting_size=lifting_size,
        rv=config.rv,
        modulation=config.modulation,
        nref=config.nref,
        cw_length=cw_length,
        full_length=_BG_PARAMETERS[base_graph]["N_short"] * lifting_size,
        rm_length=rm_length,
        nof_filler_bits=nof_filler_bits,
        cw_offset=cw_offset,
        nof_crc_bits=nof_crc_bits,
    )


def _xor_reduce(values: Any) -> Any:
    """XOR-reduce a [degree, width] bit array on GPU."""

    return (cp.sum(values.astype(cp.int32), axis=0) & cp.int32(1)).astype(cp.uint8)


def _saturated_add(left: Any, right: Any) -> Any:
    a, b = cp.broadcast_arrays(cp.asarray(left, dtype=cp.int16), cp.asarray(right, dtype=cp.int16))
    total = a.astype(cp.int32) + b.astype(cp.int32)
    finite = cp.where(cp.abs(total) > LLR_FINITE_MAX, cp.where(total > 0, 127, -127), total)
    return cp.where(
        a == -b,
        0,
        cp.where(cp.abs(a) == 127, a, cp.where(cp.abs(b) == 127, b, finite)),
    ).astype(cp.int8)


class _CupyBackend:
    """Internal CuPy implementation selected by the public backend switch."""

    backend_name = "cupy"

    def __init__(self):
        if not GPU:
            raise RuntimeError("CuPy backend was not selected by srsran_cupy.common.backend")
        self._cp = cp
        self._device_id = cp.cuda.Device().id
        self._graphs: dict[tuple[BaseGraph, int], _CupyGraph] = {}
        self._harq_buffers: dict[tuple[Any, ...], Any] = {}

    @property
    def device_name(self) -> str:
        name = cp.cuda.runtime.getDeviceProperties(self._device_id)["name"]
        return name.decode("utf-8", errors="replace") if isinstance(name, bytes) else name

    def clear_cache(self) -> None:
        self._graphs.clear()
        self._harq_buffers.clear()

    def _device_bits(self, values: Any, *, allow_filler: bool) -> Any:
        cp = self._cp
        with cp.cuda.Device(self._device_id):
            bits = cp.asarray(values, dtype=cp.uint8).reshape(-1)
            valid = (bits == 0) | (bits == 1)
            if allow_filler:
                valid |= bits == FILLER_BIT
            if not bool(cp.all(valid).item()):
                raise ContractError("bits may only contain 0, 1, or FILLER_BIT")
            return cp.ascontiguousarray(bits)

    def _crc_bits(self, bits: Any, crc_type: str) -> Any:
        return public_crc_bits(bits, crc_type, xp=cp)

    def _graph(self, base_graph: BaseGraph, lifting_size: int) -> _CupyGraph:
        key = (base_graph, lifting_size)
        if key in self._graphs:
            return self._graphs[key]
        base_matrix = np.asarray(base_graph_rows(int(base_graph), lifting_size), dtype=np.int16)
        shifted = np.where(
            base_matrix < 0,
            np.int16(-1),
            (base_matrix % lifting_size).astype(np.int16),
        )
        row_nodes_host = tuple(
            np.flatnonzero(shifted[row] >= 0).astype(np.int32)
            for row in range(shifted.shape[0])
        )
        row_shifts_host = tuple(
            shifted[row, row_nodes_host[row]].astype(np.int16)
            for row in range(shifted.shape[0])
        )
        with self._cp.cuda.Device(self._device_id):
            graph = _CupyGraph(
                matrix=self._cp.asarray(shifted),
                row_nodes=tuple(self._cp.asarray(nodes) for nodes in row_nodes_host),
                row_shifts=tuple(self._cp.asarray(shifts) for shifts in row_shifts_host),
                row_nodes_host=row_nodes_host,
                row_shifts_host=row_shifts_host,
            )
        self._graphs[key] = graph
        return graph

    def segment_tx(self, transport_block: Any, config: SegmenterConfig) -> SegmentationResult:
        cp = self._cp
        tb = self._device_bits(transport_block, allow_filler=False)
        if tb.ndim != 1 or tb.size == 0:
            raise ContractError("transport_block must be a non-empty vector")

        base_graph = BaseGraph(config.base_graph)
        tbs = int(tb.size)
        tb_crc_length = _compute_tb_crc_bits(tbs)
        nof_segments = _compute_nof_codeblocks(tbs, base_graph)
        lifting_size = _compute_lifting_size(tbs, base_graph, nof_segments)
        segment_length = _BG_PARAMETERS[base_graph]["K"] * lifting_size
        tb_and_crc_length = tbs + tb_crc_length
        tb_bits_out = tb_and_crc_length + (24 * nof_segments if nof_segments > 1 else 0)
        cb_crc_length = 24 if nof_segments > 1 else 0
        cb_info_bits = ceil(tb_bits_out / nof_segments) - cb_crc_length
        zero_pad = (cb_info_bits + cb_crc_length) * nof_segments - tb_bits_out
        nof_filler_bits = segment_length - cb_info_bits - cb_crc_length

        if config.nof_ch_symbols % config.nof_layers:
            raise ContractError("nof_ch_symbols must be divisible by nof_layers")
        symbols_per_layer = config.nof_ch_symbols // config.nof_layers
        nof_short_segments = nof_segments - (symbols_per_layer % nof_segments)
        cw_length = config.nof_ch_symbols * config.modulation.q_m
        tb_crc = self._crc_bits(tb, "CRC16" if tb_crc_length == 16 else "CRC24A")

        codeblocks: list[TransmitCodeBlock] = []
        cw_offset = 0
        tb_offset = 0
        for index in range(nof_segments):
            last = index == nof_segments - 1
            used_bits = cb_info_bits - (tb_crc_length + zero_pad if last else 0)
            pieces = [tb[tb_offset : tb_offset + used_bits]]
            tb_offset += used_bits
            if last:
                pieces.append(tb_crc)
                if zero_pad:
                    pieces.append(cp.zeros(zero_pad, dtype=cp.uint8))
            codeblock = cp.concatenate(pieces)
            if cb_crc_length:
                codeblock = cp.concatenate([codeblock, self._crc_bits(codeblock, "CRC24B")])
            codeblock = cp.concatenate(
                [codeblock, cp.full(nof_filler_bits, FILLER_BIT, dtype=cp.uint8)]
            )

            if index < nof_short_segments:
                symbols_per_segment = symbols_per_layer // nof_segments
            else:
                symbols_per_segment = ceil(symbols_per_layer / nof_segments)
            rm_length = symbols_per_segment * config.nof_layers * config.modulation.q_m
            metadata = _metadata(
                base_graph,
                lifting_size,
                config,
                cw_length,
                rm_length,
                cw_offset,
                nof_filler_bits,
                tb_crc_length if nof_segments == 1 else cb_crc_length,
            )
            codeblocks.append(TransmitCodeBlock(bits=codeblock, metadata=metadata))
            cw_offset += rm_length

        if tb_offset + tb_crc_length != tb_and_crc_length or cw_offset != cw_length:
            raise RuntimeError("GPU segmentation offset invariants failed")
        return SegmentationResult(
            codeblocks=tuple(codeblocks),
            tb_crc_bits=tb_crc_length,
            zero_pad_bits=zero_pad,
            segment_length=segment_length,
            cw_length=cw_length,
        )

    def segment_rx(
        self, codeword_llrs: Any, tbs: int, config: SegmenterConfig
    ) -> tuple[RxCodeBlock, ...]:
        cp = self._cp
        llrs = cp.asarray(codeword_llrs).reshape(-1)
        expected = config.nof_ch_symbols * config.modulation.q_m
        if llrs.size != expected:
            raise ContractError(f"codeword LLR count must be {expected}, got {llrs.size}")
        base_graph = BaseGraph(config.base_graph)
        nof_segments = _compute_nof_codeblocks(tbs, base_graph)
        lifting_size = _compute_lifting_size(tbs, base_graph, nof_segments)
        segment_length = _BG_PARAMETERS[base_graph]["K"] * lifting_size
        tb_crc_length = _compute_tb_crc_bits(tbs)
        tb_bits_out = tbs + tb_crc_length + (24 * nof_segments if nof_segments > 1 else 0)
        cb_crc_length = 24 if nof_segments > 1 else 0
        cb_info_bits = ceil(tb_bits_out / nof_segments) - cb_crc_length
        nof_filler_bits = segment_length - cb_info_bits - cb_crc_length
        symbols_per_layer = config.nof_ch_symbols // config.nof_layers
        nof_short_segments = nof_segments - (symbols_per_layer % nof_segments)

        result: list[RxCodeBlock] = []
        cw_offset = 0
        for index in range(nof_segments):
            if index < nof_short_segments:
                symbols_per_segment = symbols_per_layer // nof_segments
            else:
                symbols_per_segment = ceil(symbols_per_layer / nof_segments)
            rm_length = symbols_per_segment * config.nof_layers * config.modulation.q_m
            metadata = _metadata(
                base_graph,
                lifting_size,
                config,
                int(llrs.size),
                rm_length,
                cw_offset,
                nof_filler_bits,
                tb_crc_length if nof_segments == 1 else cb_crc_length,
            )
            result.append(RxCodeBlock(llrs=llrs[cw_offset : cw_offset + rm_length], metadata=metadata))
            cw_offset += rm_length
        return tuple(result)

    def encode(self, codeblock_bits: Any, config: EncoderConfig) -> EncodedCodeBlock:
        cp = self._cp
        bits = self._device_bits(codeblock_bits, allow_filler=True)
        bits = cp.where(bits == FILLER_BIT, cp.uint8(0), bits).astype(cp.uint8)
        base_graph = BaseGraph(config.base_graph)
        parameters = _BG_PARAMETERS[base_graph]
        z = config.lifting_size
        k = parameters["K"]
        m = parameters["M"]
        n_full = parameters["N_full"]
        if bits.size != k * z:
            raise ContractError(f"encoder input length must be {k * z}, got {bits.size}")

        graph = self._graph(base_graph, z)
        codeblock = cp.zeros(n_full * z, dtype=cp.uint8)
        codeblock[: bits.size] = bits
        message_matrix = codeblock[: k * z].reshape(k, z)
        aux = cp.zeros((4, z), dtype=cp.uint8)
        offsets = cp.arange(z, dtype=cp.int32)

        for check_node in range(4):
            nodes = graph.row_nodes[check_node]
            shifts = graph.row_shifts[check_node]
            mask = nodes < k
            connected = nodes[mask]
            if connected.size:
                connected_shifts = shifts[mask]
                rotated = cp.take_along_axis(
                    message_matrix[connected],
                    (offsets[None, :] + connected_shifts[:, None]) % z,
                    axis=1,
                )
                aux[check_node] = _xor_reduce(rotated)

        skips = [(k + parity) * z for parity in range(4)]
        if base_graph is BaseGraph.BG1:
            if lifting_index()[z] == 6:
                source = (offsets - 105) % z
                parity0 = aux[0][source] ^ aux[1][source] ^ aux[2][source] ^ aux[3][source]
                parity1 = aux[0] ^ parity0
                parity3 = aux[3] ^ parity0
                parity2 = aux[2] ^ parity3
            else:
                parity0 = aux[0] ^ aux[1] ^ aux[2] ^ aux[3]
                parity1 = aux[0] ^ cp.roll(parity0, -1)
                parity3 = aux[3] ^ cp.roll(parity0, -1)
                parity2 = aux[2] ^ parity3
        else:
            if lifting_index()[z] in (3, 7):
                parity0 = aux[0] ^ aux[1] ^ aux[2] ^ aux[3]
                parity0_next = cp.roll(parity0, -1)
                parity1 = aux[0] ^ parity0_next
                parity2 = aux[1] ^ parity1
                parity3 = aux[3] ^ parity0_next
            else:
                source = (offsets - 1) % z
                parity0 = aux[0][source] ^ aux[1][source] ^ aux[2][source] ^ aux[3][source]
                parity1 = aux[0] ^ parity0
                parity2 = aux[1] ^ parity1
                parity3 = aux[3] ^ parity0
        for parity, offset in zip((parity0, parity1, parity2, parity3), skips):
            codeblock[offset : offset + z] = parity

        for check_node in range(4, m):
            nodes = graph.row_nodes[check_node]
            shifts = graph.row_shifts[check_node]
            accumulator = cp.zeros(z, dtype=cp.uint8)
            systematic_mask = nodes < k
            systematic_nodes = nodes[systematic_mask]
            if systematic_nodes.size:
                rotated = cp.take_along_axis(
                    codeblock.reshape(n_full, z)[systematic_nodes],
                    (offsets[None, :] + shifts[systematic_mask][:, None]) % z,
                    axis=1,
                )
                accumulator ^= _xor_reduce(rotated)
            parity_mask = (nodes >= k) & (nodes < k + 4)
            parity_nodes = nodes[parity_mask]
            if parity_nodes.size:
                rotated = cp.take_along_axis(
                    codeblock.reshape(n_full, z)[parity_nodes],
                    (offsets[None, :] + shifts[parity_mask][:, None]) % z,
                    axis=1,
                )
                accumulator ^= _xor_reduce(rotated)
            start = (k + check_node) * z
            codeblock[start : start + z] = accumulator

        encoded = codeblock[2 * z :]
        metadata = CodeBlockMetadata(
            base_graph=base_graph,
            lifting_size=z,
            nref=config.nref,
            full_length=int(encoded.size),
            nof_crc_bits=0,
        )
        return EncodedCodeBlock(bits=encoded, metadata=metadata)

    def rate_match(self, encoded_bits: Any, metadata: CodeBlockMetadata) -> RateMatchedCodeBlock:
        cp = self._cp
        codeblock = self._device_bits(encoded_bits, allow_filler=True)
        base_graph = BaseGraph(metadata.base_graph)
        parameters = _BG_PARAMETERS[base_graph]
        block_length = int(codeblock.size)
        lifting_size = block_length // parameters["N_short"]
        if block_length % parameters["N_short"] or lifting_size != metadata.lifting_size:
            raise ContractError("encoded codeblock and metadata do not describe one BG/Zc")
        buffer_length = min(metadata.nref, block_length) if metadata.nref > 0 else block_length
        systematic_bits = (parameters["K"] - 2) * lifting_size
        filler_start = systematic_bits - metadata.nof_filler_bits
        filler_stop = systematic_bits
        shift_k0 = int(
            np.floor(
                _RV_SHIFT_FACTOR[base_graph][metadata.rv]
                * buffer_length
                / block_length
            )
        ) * lifting_size
        q_m = metadata.modulation.q_m
        if metadata.rm_length % q_m:
            raise ContractError("rate-matched length must be divisible by Qm")

        selected = cp.empty(metadata.rm_length, dtype=cp.uint8)
        output_index = 0
        input_index = shift_k0
        while output_index < metadata.rm_length:
            if filler_start <= input_index < filler_stop:
                input_index = filler_stop
            chunk_stop = filler_start if input_index < filler_start else buffer_length
            count = min(chunk_stop - input_index, metadata.rm_length - output_index)
            if count <= 0:
                input_index = filler_stop % buffer_length
                continue
            selected[output_index : output_index + count] = codeblock[
                input_index : input_index + count
            ]
            output_index += count
            input_index = (input_index + count) % buffer_length
        symbols = metadata.rm_length // q_m
        interleaved = cp.ascontiguousarray(selected.reshape(q_m, symbols).T).reshape(-1)
        return RateMatchedCodeBlock(
            bits=interleaved,
            metadata=metadata,
            buffer_start_index=shift_k0,
        )

    @staticmethod
    def _harq_key(metadata: CodeBlockMetadata) -> tuple[Any, ...]:
        return (
            metadata.base_graph,
            metadata.lifting_size,
            metadata.rv,
            metadata.modulation,
            metadata.nref,
            metadata.full_length,
            metadata.cw_offset,
        )

    def rate_dematch(
        self,
        rate_matched_llrs: Any,
        metadata: CodeBlockMetadata,
        *,
        new_data: bool = True,
    ) -> DematchedCodeBlock:
        cp = self._cp
        source = cp.asarray(rate_matched_llrs, dtype=cp.int16).reshape(-1)
        base_graph = BaseGraph(metadata.base_graph)
        parameters = _BG_PARAMETERS[base_graph]
        block_length = metadata.full_length
        lifting_size = block_length // parameters["N_short"]
        q_m = metadata.modulation.q_m
        symbols = int(source.size) // q_m
        if symbols * q_m != source.size:
            raise ContractError("rate-matched LLR count must be divisible by Qm")
        deinterleaved = cp.ascontiguousarray(source.reshape(symbols, q_m).T).reshape(-1)
        buffer_length = min(metadata.nref, block_length) if metadata.nref > 0 else block_length
        systematic_bits = (parameters["K"] - 2) * lifting_size
        info_bits = systematic_bits - metadata.nof_filler_bits
        key = self._harq_key(metadata)
        if new_data:
            output = cp.zeros(block_length, dtype=cp.int8)
        else:
            previous = self._harq_buffers.get(key)
            output = previous.copy() if previous is not None else cp.zeros(block_length, dtype=cp.int8)
        shift_k0 = int(
            np.floor(
                _RV_SHIFT_FACTOR[base_graph][metadata.rv]
                * buffer_length
                / block_length
            )
        ) * lifting_size

        indices = cp.empty(deinterleaved.size, dtype=cp.int32)
        output_offset = 0
        tmp_index = shift_k0
        filler_start = info_bits
        filler_stop = systematic_bits
        while output_offset < deinterleaved.size:
            if filler_start <= tmp_index < filler_stop:
                tmp_index = filler_stop
            chunk_stop = filler_start if tmp_index < filler_start else buffer_length
            count = min(chunk_stop - tmp_index, deinterleaved.size - output_offset)
            if count <= 0:
                tmp_index = filler_stop % buffer_length
                continue
            indices[output_offset : output_offset + count] = (
                tmp_index + cp.arange(count, dtype=cp.int32)
            ) % buffer_length
            output_offset += count
            tmp_index = (tmp_index + count) % buffer_length
        if new_data:
            accumulator = cp.zeros(block_length, dtype=cp.int32)
        else:
            accumulator = output.astype(cp.int32)
        cp.add.at(accumulator, indices, deinterleaved.astype(cp.int32))
        output = cp.clip(
            accumulator, -LLR_FINITE_MAX, LLR_FINITE_MAX
        ).astype(cp.int8)
        output[filler_start:filler_stop] = LLR_INFINITY
        self._harq_buffers[key] = output.copy()
        return DematchedCodeBlock(
            llrs=output,
            metadata=metadata,
            combined_with_previous=not new_data,
        )

    def decode(self, codeword_llrs: Any, config: DecoderConfig) -> DecodeResult:
        cp = self._cp
        llrs = cp.asarray(codeword_llrs, dtype=cp.int32).reshape(-1)
        base_graph = BaseGraph(config.base_graph)
        parameters = _BG_PARAMETERS[base_graph]
        z = config.lifting_size
        k = parameters["K"]
        n_full = parameters["N_full"]
        m = parameters["M"]
        graph = self._graph(base_graph, z)
        soft = cp.zeros((n_full, z), dtype=cp.int32)
        clamped = cp.clip(llrs, -64, 64)
        copied = min((int(llrs.size) // z) * z, (n_full - 2) * z)
        if copied:
            soft[2 : 2 + copied // z] = clamped[:copied].reshape(-1, z)
        codeblock_length = max(int(llrs.size) + 2 * z, k * z + 4 * z)
        codeblock_length = ceil(codeblock_length / z) * z
        nof_layers = min(codeblock_length // z - k, m)
        offsets = cp.arange(z, dtype=cp.int32)
        converged = False

        for iteration in range(config.max_iterations):
            for check_node in range(nof_layers):
                nodes = graph.row_nodes[check_node]
                shifts = graph.row_shifts[check_node]
                if nodes.size == 0:
                    continue
                v2c = soft[nodes]
                rotated = cp.take_along_axis(
                    v2c,
                    (offsets[None, :] + shifts[:, None]) % z,
                    axis=1,
                )
                absolute = cp.abs(rotated)
                first_index = cp.argmin(absolute, axis=0).astype(cp.int32)
                first = cp.min(absolute, axis=0)
                edge_index = cp.arange(nodes.size, dtype=cp.int32)
                masked = cp.where(
                    edge_index[:, None] == first_index[None, :],
                    cp.int32(LLR_INFINITY),
                    absolute,
                )
                second = cp.min(masked, axis=0)
                second = cp.where(cp.isinf(second), first, second)
                sign = _xor_reduce((rotated < 0).astype(cp.uint8))
                reverse = (offsets[None, :] + z - shifts[:, None]) % z
                selected_first = first[reverse]
                selected_second = second[reverse]
                selected_index = first_index[reverse]
                selected_sign = sign[reverse]
                value = cp.where(
                    selected_index != edge_index[:, None],
                    selected_first,
                    selected_second,
                )
                value = cp.where(
                    cp.isinf(value),
                    cp.int32(LLR_FINITE_MAX),
                    cp.round(value * 0.8),
                ).astype(cp.int32)
                final_sign = selected_sign ^ (v2c < 0).astype(cp.uint8)
                c2v = cp.where(final_sign == 0, value, -value)
                combined = v2c + c2v
                soft[nodes] = cp.where(
                    combined > LLR_FINITE_MAX,
                    cp.int32(LLR_INFINITY),
                    cp.where(
                        combined < -LLR_FINITE_MAX,
                        cp.int32(-LLR_INFINITY),
                        combined,
                    ),
                )
            hard = (soft[:k].reshape(-1) <= 0).astype(cp.uint8)
            converged = self._converged(soft, graph, nof_layers, z)
            if converged and config.early_termination and iteration + 1 >= config.min_iterations:
                return DecodeResult(
                    bits=hard,
                    success=True,
                    converged=True,
                    iterations=iteration + 1,
                    crc_ok=None,
                )
        hard = (soft[:k].reshape(-1) <= 0).astype(cp.uint8)
        return DecodeResult(
            bits=hard,
            success=converged,
            converged=converged,
            iterations=config.max_iterations,
            crc_ok=None,
        )

    def decode_batch(
        self, codeword_llrs: Any, config: DecoderConfig
    ) -> tuple[DecodeResult, ...]:
        """Decode equal-length codewords as one GPU batch.

        This additive entry accelerates official vector sweeps while preserving
        the frozen single-codeblock ``decode`` semantics.
        """

        cp = self._cp
        llrs = cp.asarray(codeword_llrs, dtype=cp.int32)
        if llrs.ndim == 1:
            llrs = llrs.reshape(1, -1)
        if llrs.ndim != 2 or llrs.shape[0] == 0 or llrs.shape[1] == 0:
            raise ContractError("batched LLRs must have shape [batch, length]")
        batch, input_length = map(int, llrs.shape)
        base_graph = BaseGraph(config.base_graph)
        parameters = _BG_PARAMETERS[base_graph]
        z = config.lifting_size
        k = parameters["K"]
        n_full = parameters["N_full"]
        m = parameters["M"]
        graph = self._graph(base_graph, z)
        soft = cp.zeros((batch, n_full, z), dtype=cp.int32)
        copied = min((input_length // z) * z, (n_full - 2) * z)
        if copied:
            soft[:, 2 : 2 + copied // z, :] = cp.clip(
                llrs[:, :copied], -64, 64
            ).reshape(batch, -1, z)
        codeblock_length = max(input_length + 2 * z, k * z + 4 * z)
        codeblock_length = ceil(codeblock_length / z) * z
        nof_layers = min(codeblock_length // z - k, m)
        offsets = cp.arange(z, dtype=cp.int32)
        iteration_used = config.max_iterations

        for iteration in range(config.max_iterations):
            for check_node in range(nof_layers):
                nodes = graph.row_nodes[check_node]
                shifts = graph.row_shifts[check_node]
                if nodes.size == 0:
                    continue
                v2c = soft[:, nodes, :]
                spread_indices = (
                    offsets[None, None, :] + shifts[None, :, None]
                ) % z
                batch_index = cp.arange(batch, dtype=cp.int32)[:, None, None]
                edge_axis = cp.arange(nodes.size, dtype=cp.int32)[None, :, None]
                rotated = v2c[
                    batch_index,
                    edge_axis,
                    cp.broadcast_to(spread_indices, (batch, nodes.size, z)),
                ]
                absolute = cp.abs(rotated)
                first_index = cp.argmin(absolute, axis=1).astype(cp.int32)
                first = cp.min(absolute, axis=1)
                edge_index = cp.arange(nodes.size, dtype=cp.int32)
                masked = cp.where(
                    edge_index[None, :, None] == first_index[:, None, :],
                    cp.int32(LLR_INFINITY),
                    absolute,
                )
                second = cp.min(masked, axis=1)
                second = cp.where(cp.isinf(second), first, second)
                sign = (
                    cp.sum((rotated < 0).astype(cp.int32), axis=1) & cp.int32(1)
                ).astype(cp.uint8)
                reverse = (
                    offsets[None, None, :] + z - shifts[None, :, None]
                ) % z
                reverse = cp.broadcast_to(reverse, (batch, nodes.size, z))
                selected_first = first[batch_index, reverse]
                selected_second = second[batch_index, reverse]
                selected_index = first_index[batch_index, reverse]
                selected_sign = sign[batch_index, reverse]
                value = cp.where(
                    selected_index != edge_index[None, :, None],
                    selected_first,
                    selected_second,
                )
                value = cp.where(
                    cp.isinf(value),
                    cp.int32(LLR_FINITE_MAX),
                    cp.round(value * 0.8),
                ).astype(cp.int32)
                final_sign = selected_sign ^ (v2c < 0).astype(cp.uint8)
                c2v = cp.where(final_sign == 0, value, -value)
                combined = v2c + c2v
                soft[:, nodes, :] = cp.where(
                    combined > LLR_FINITE_MAX,
                    cp.int32(LLR_INFINITY),
                    cp.where(
                        combined < -LLR_FINITE_MAX,
                        cp.int32(-LLR_INFINITY),
                        combined,
                    ),
                )
            converged = self._converged_batch(soft, graph, nof_layers, z)
            if (
                config.early_termination
                and iteration + 1 >= config.min_iterations
                and bool(cp.all(converged).item())
            ):
                iteration_used = iteration + 1
                break

        converged_flags = self._converged_batch(soft, graph, nof_layers, z).tolist()
        bits = (soft[:, :k, :].reshape(batch, -1) <= 0).astype(cp.uint8)
        return tuple(
            DecodeResult(
                bits=bits[index],
                success=bool(converged_flags[index]),
                converged=bool(converged_flags[index]),
                iterations=iteration_used,
                crc_ok=None,
            )
            for index in range(batch)
        )

    def _converged(self, soft: Any, graph: _CupyGraph, nof_layers: int, z: int) -> bool:
        cp = self._cp
        hard = (soft <= 0).astype(cp.uint8)
        syndrome = cp.zeros(nof_layers, dtype=cp.uint8)
        for check_node in range(nof_layers):
            values = cp.zeros(z, dtype=cp.uint8)
            for node, shift in zip(
                graph.row_nodes_host[check_node].tolist(),
                graph.row_shifts_host[check_node].tolist(),
            ):
                values ^= cp.roll(hard[int(node)], -int(shift))
            syndrome[check_node] = cp.any(values).astype(cp.uint8)
        return bool(cp.all(syndrome == 0).item())

    def _converged_batch(
        self, soft: Any, graph: _CupyGraph, nof_layers: int, z: int
    ) -> Any:
        cp = self._cp
        hard = (soft <= 0).astype(cp.uint8)
        syndrome = cp.zeros((soft.shape[0], nof_layers), dtype=cp.uint8)
        for check_node in range(nof_layers):
            values = cp.zeros((soft.shape[0], z), dtype=cp.uint8)
            for node, shift in zip(
                graph.row_nodes_host[check_node].tolist(),
                graph.row_shifts_host[check_node].tolist(),
            ):
                values ^= cp.roll(hard[:, int(node), :], -int(shift), axis=1)
            syndrome[:, check_node] = cp.any(values, axis=1).astype(cp.uint8)
        return cp.all(syndrome == 0, axis=1)
