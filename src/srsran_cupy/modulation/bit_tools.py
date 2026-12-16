from __future__ import annotations

from dataclasses import dataclass

from srsran_cupy.common.backend import xp


def bit_pack(unpacked: xp.ndarray, offset: int = 0) -> xp.ndarray:
    if offset < 0:
        raise ValueError(f"offset must be non-negative, got {offset}")
    bits = xp.asarray(unpacked, dtype=xp.uint8).ravel() & xp.uint8(1)
    length_bits = int(bits.size)
    total_bits = offset + length_bits
    if total_bits == 0:
        return xp.empty(0, dtype=xp.uint8)
    nof_bytes = (total_bits + 7) // 8
    padded = xp.zeros(nof_bytes * 8, dtype=xp.uint8)
    if length_bits > 0:
        padded[offset : offset + length_bits] = bits
    grouped = padded.reshape(nof_bytes, 8)
    packed = (
        (grouped[:, 0] << 7)
        | (grouped[:, 1] << 6)
        | (grouped[:, 2] << 5)
        | (grouped[:, 3] << 4)
        | (grouped[:, 4] << 3)
        | (grouped[:, 5] << 2)
        | (grouped[:, 6] << 1)
        | grouped[:, 7]
    )
    return packed.astype(xp.uint8, copy=False)


def bit_unpack(packed: xp.ndarray, length_bits: int, offset: int = 0) -> xp.ndarray:
    if length_bits < 0:
        raise ValueError(f"length_bits must be non-negative, got {length_bits}")
    if offset < 0:
        raise ValueError(f"offset must be non-negative, got {offset}")
    packed_arr = xp.asarray(packed, dtype=xp.uint8).ravel()
    capacity_bits = int(packed_arr.size) * 8
    if offset + length_bits > capacity_bits:
        raise ValueError(
            f"Requested range [{offset}, {offset + length_bits}) exceeds buffer capacity {capacity_bits}"
        )
    if length_bits == 0:
        return xp.empty(0, dtype=xp.uint8)
    start_byte = offset // 8
    end_byte = (offset + length_bits + 7) // 8
    sub_bytes = packed_arr[start_byte:end_byte]
    shifts = xp.array([7, 6, 5, 4, 3, 2, 1, 0], dtype=xp.uint8)
    unpacked_slice = ((sub_bytes[:, None] >> shifts[None, :]) & xp.uint8(1)).ravel()
    local_offset = offset % 8
    return unpacked_slice[local_offset : local_offset + length_bits].copy()


def bits_to_uint(unpacked: xp.ndarray, group_size: int) -> xp.ndarray:
    if not 1 <= group_size <= 32:
        raise ValueError(f"group_size must be in [1, 32], got {group_size}")
    bits = xp.asarray(unpacked, dtype=xp.uint8).ravel() & xp.uint8(1)
    total_bits = int(bits.size)
    if total_bits % group_size != 0:
        raise ValueError(f"Input bit length {total_bits} is not a multiple of group_size {group_size}")
    if total_bits == 0:
        return xp.empty(0, dtype=xp.uint32)
    nof_groups = total_bits // group_size
    grouped = bits.reshape(nof_groups, group_size).astype(xp.uint32)
    shifts = xp.arange(group_size - 1, -1, -1, dtype=xp.int32).astype(xp.uint32)
    return xp.sum(grouped << shifts[None, :], axis=1, dtype=xp.uint32)


def uint_to_bits(values: xp.ndarray, group_size: int) -> xp.ndarray:
    if not 1 <= group_size <= 32:
        raise ValueError(f"group_size must be in [1, 32], got {group_size}")
    vals = xp.asarray(values, dtype=xp.uint32).ravel()
    if int(vals.size) == 0:
        return xp.empty(0, dtype=xp.uint8)
    shifts = xp.arange(group_size - 1, -1, -1, dtype=xp.int32).astype(xp.uint32)
    return ((vals[:, None] >> shifts[None, :]) & xp.uint32(1)).astype(xp.uint8).ravel()


def copy_offset(
    dst: xp.ndarray,
    dst_offset: int,
    src: xp.ndarray,
    src_offset: int,
    nof_bits: int,
) -> xp.ndarray:
    if dst_offset < 0 or src_offset < 0 or nof_bits < 0:
        raise ValueError("Offsets and nof_bits must be non-negative")
    if not isinstance(dst, xp.ndarray) or dst.dtype != xp.uint8 or dst.ndim != 1:
        raise ValueError("dst must be a 1D uint8 array")
    src_arr = xp.asarray(src, dtype=xp.uint8).ravel()
    if src_offset + nof_bits > int(src_arr.size) * 8:
        raise ValueError("Source range exceeds src buffer capacity")
    if dst_offset + nof_bits > int(dst.size) * 8:
        raise ValueError("Destination range exceeds dst buffer capacity")
    if nof_bits == 0:
        return dst
    src_bits = bit_unpack(src_arr, nof_bits, offset=src_offset)
    dst_start_byte = dst_offset // 8
    dst_end_byte = (dst_offset + nof_bits + 7) // 8
    dst_span_bytes = dst_end_byte - dst_start_byte
    dst_span_bits = bit_unpack(dst[dst_start_byte:dst_end_byte], dst_span_bytes * 8, offset=0)
    local_start = dst_offset % 8
    dst_span_bits[local_start : local_start + nof_bits] = src_bits
    dst[dst_start_byte:dst_end_byte] = bit_pack(dst_span_bits, offset=0)
    return dst


@dataclass(frozen=True)
class BitBuffer:
    data: xp.ndarray
    length_bits: int
    bit_offset: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.data, xp.ndarray) or self.data.ndim != 1 or self.data.dtype != xp.uint8:
            raise ValueError("BitBuffer.data must be a 1D uint8 array")
        if self.length_bits < 0:
            raise ValueError(f"length_bits must be non-negative, got {self.length_bits}")
        if self.bit_offset < 0:
            raise ValueError(f"bit_offset must be non-negative, got {self.bit_offset}")
        if self.bit_offset + self.length_bits > int(self.data.size) * 8:
            raise ValueError("BitBuffer range exceeds underlying byte capacity")

    def __len__(self) -> int:
        return self.length_bits

    @classmethod
    def from_bytes(
        cls,
        data: xp.ndarray | bytes | bytearray,
        length_bits: int | None = None,
        bit_offset: int = 0,
    ) -> BitBuffer:
        if isinstance(data, (bytes, bytearray)):
            arr = xp.asarray(bytearray(data), dtype=xp.uint8)
        else:
            arr = xp.asarray(data, dtype=xp.uint8).ravel()
        resolved_length = int(arr.size) * 8 - bit_offset if length_bits is None else length_bits
        return cls(data=arr, length_bits=resolved_length, bit_offset=bit_offset)

    @classmethod
    def from_unpacked(cls, bits: xp.ndarray, bit_offset: int = 0) -> BitBuffer:
        arr = xp.asarray(bits, dtype=xp.uint8).ravel()
        packed = bit_pack(arr, offset=bit_offset)
        return cls(data=packed, length_bits=int(arr.size), bit_offset=bit_offset)

    @classmethod
    def zeros(cls, length_bits: int) -> BitBuffer:
        if length_bits < 0:
            raise ValueError(f"length_bits must be non-negative, got {length_bits}")
        nof_bytes = (length_bits + 7) // 8
        return cls(data=xp.zeros(nof_bytes, dtype=xp.uint8), length_bits=length_bits, bit_offset=0)

    @classmethod
    def ones(cls, length_bits: int) -> BitBuffer:
        if length_bits < 0:
            raise ValueError(f"length_bits must be non-negative, got {length_bits}")
        nof_bytes = (length_bits + 7) // 8
        data = xp.full(nof_bytes, 0xFF, dtype=xp.uint8)
        rem = length_bits % 8
        if rem != 0:
            data[-1] = xp.uint8((0xFF << (8 - rem)) & 0xFF)
        return cls(data=data, length_bits=length_bits, bit_offset=0)

    def to_unpacked(self) -> xp.ndarray:
        return bit_unpack(self.data, self.length_bits, offset=self.bit_offset)

    def to_packed_aligned(self) -> xp.ndarray:
        if self.length_bits == 0:
            return xp.empty(0, dtype=xp.uint8)
        if self.bit_offset % 8 == 0:
            start_byte = self.bit_offset // 8
            nof_bytes = (self.length_bits + 7) // 8
            out = self.data[start_byte : start_byte + nof_bytes].copy()
            rem = self.length_bits % 8
            if rem != 0:
                out[-1] &= xp.uint8((0xFF << (8 - rem)) & 0xFF)
            return out
        return bit_pack(self.to_unpacked(), offset=0)

    def slice(self, start: int, length: int) -> BitBuffer:
        if start < 0 or length < 0 or start + length > self.length_bits:
            raise ValueError(f"Slice [{start}, {start + length}) out of bounds for length {self.length_bits}")
        return BitBuffer(data=self.data, length_bits=length, bit_offset=self.bit_offset + start)

    def extract(self, start: int, width: int) -> int:
        if not 0 <= width <= 32:
            raise ValueError(f"width must be in [0, 32], got {width}")
        if start < 0 or start + width > self.length_bits:
            raise ValueError(f"Extract [{start}, {start + width}) out of bounds for length {self.length_bits}")
        if width == 0:
            return 0
        bits = bit_unpack(self.data, width, offset=self.bit_offset + start)
        return int(bits_to_uint(bits, width)[0].item())

    def insert(self, value: int, start: int, width: int) -> BitBuffer:
        if not 0 <= width <= 32:
            raise ValueError(f"width must be in [0, 32], got {width}")
        if start < 0 or start + width > self.length_bits:
            raise ValueError(f"Insert [{start}, {start + width}) out of bounds for length {self.length_bits}")
        if value < 0 or value >= (1 << width):
            raise ValueError(f"value {value} does not fit in {width} bits")
        if width == 0:
            return self
        bits = uint_to_bits(xp.array([value], dtype=xp.uint32), width)
        packed_val = bit_pack(bits, offset=0)
        copy_offset(self.data, self.bit_offset + start, packed_val, 0, width)
        return self

    def equals(self, other: BitBuffer) -> bool:
        if self.length_bits != other.length_bits:
            return False
        if self.length_bits == 0:
            return True
        return bool(xp.array_equal(self.to_packed_aligned(), other.to_packed_aligned()))
