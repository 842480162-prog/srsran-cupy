"""固定的公开配置和结果类型；导入本模块不会加载 CUDA。

迁移自本地 channel_processors_交付/src/rfai_sch/api.py，沿用项目 AGPL-3.0 许可。"""

from dataclasses import dataclass, field, fields
from typing import Any, Dict, Literal, Mapping, Optional, Tuple
import math


@dataclass(frozen=True)
class ReservedRE:
    rb_begin: int
    rb_end: int
    rb_stride: int
    re_offsets: Tuple[int, ...]
    symbols: Tuple[int, ...]

    @classmethod
    def from_dict(cls, value: Mapping):
        d = dict(value)
        for key in ('re_offsets', 'symbols'):
            d[key] = tuple(d[key])
        return cls(**d)

    def validate(self, grid_n_rb: int):
        if any(type(x) is not int for x in (self.rb_begin,self.rb_end,self.rb_stride)):
            raise TypeError('reserved RB values must be integers')
        if not isinstance(self.re_offsets,tuple) or not isinstance(self.symbols,tuple):
            raise TypeError('reserved offsets and symbols must be tuples')
        if not 0 <= self.rb_begin < self.rb_end <= grid_n_rb or self.rb_stride < 1:
            raise ValueError('invalid reserved RB interval/stride')
        if any(type(x) is not int or not 0 <= x < 12 for x in self.re_offsets):
            raise ValueError('invalid reserved RE offset')
        if any(type(x) is not int or not 0 <= x < 14 for x in self.symbols):
            raise ValueError('invalid reserved symbol')


@dataclass(frozen=True)
class SchConfig:
    direction: Literal['pdsch', 'pusch']
    grid_n_rb: int
    numerology: int
    slot_index: int
    cp: Literal['normal']
    rnti: int
    n_id: int
    bwp_start_rb: int
    bwp_size_rb: int
    rb_start: int
    rb_count: int
    start_symbol: int
    nof_symbols: int
    modulation: Literal['QPSK', '16QAM', '64QAM', '256QAM']
    nof_layers: int
    base_graph: Literal[1, 2]
    rv: int
    tbs_bits: int
    tbs_lbrm_bytes: int
    dmrs_type: Literal[1, 2]
    dmrs_scrambling_id: int
    n_scid: int
    dmrs_symbols: Tuple[int, ...]
    cdm_groups_without_data: int
    reserved: Tuple[ReservedRE, ...]
    dmrs_reference: Literal['CRB0', 'PRB0']
    rx_ports: Tuple[int, ...]
    dc_position: Optional[int]
    transform_precoding: bool
    uci_harq_bits: int
    uci_csi1_bits: int
    uci_csi2_bits: int
    new_data: bool

    @classmethod
    def from_dict(cls, value: Mapping):
        d = dict(value)
        for key in ('dmrs_symbols', 'rx_ports'):
            d[key] = tuple(d[key])
        d['reserved'] = tuple(x if isinstance(x, ReservedRE) else ReservedRE.from_dict(x) for x in d['reserved'])
        cfg = cls(**d)
        cfg.validate()
        return cfg

    def validate(self):
        for f in fields(self):
            if f.type is int and type(getattr(self, f.name)) is not int:
                raise TypeError(f'{f.name} must be an integer')
        if type(self.base_graph) is not int or type(self.dmrs_type) is not int:
            raise TypeError('base_graph and dmrs_type must be integers')
        if type(self.transform_precoding) is not bool or type(self.new_data) is not bool:
            raise TypeError('transform_precoding and new_data must be booleans')
        if not isinstance(self.dmrs_symbols,tuple) or not isinstance(self.rx_ports,tuple) or not isinstance(self.reserved,tuple):
            raise TypeError('DMRS symbols, RX ports and reserved patterns must be tuples')
        if any(type(x) is not int for x in self.dmrs_symbols+self.rx_ports):
            raise TypeError('DMRS symbols and RX ports must contain integers')
        if self.dc_position is not None and type(self.dc_position) is not int:
            raise TypeError('DC position must be integer or None')
        if self.direction not in ('pdsch', 'pusch'):
            raise ValueError('invalid direction')
        if self.cp != 'normal' or self.nof_layers != 1 or self.transform_precoding:
            raise NotImplementedError('only normal CP, one layer, no transform precoding supported')
        if self.modulation != 'QPSK' or self.dmrs_type != 1:
            raise NotImplementedError('processor supports QPSK and DMRS type 1')
        if any((self.uci_harq_bits, self.uci_csi1_bits, self.uci_csi2_bits)) or not self.new_data:
            raise NotImplementedError('UCI and HARQ soft combining are unsupported')
        if not 1 <= self.grid_n_rb <= 275 or not 0 <= self.numerology <= 4 or self.slot_index < 0:
            raise ValueError('invalid grid/numerology/slot')
        if not (0 <= self.bwp_start_rb < self.grid_n_rb and 1 <= self.bwp_size_rb <= self.grid_n_rb-self.bwp_start_rb):
            raise ValueError('invalid BWP')
        if not (0 <= self.rb_start < self.bwp_size_rb and 1 <= self.rb_count <= self.bwp_size_rb-self.rb_start):
            raise ValueError('invalid RB allocation')
        if not (0 <= self.start_symbol < 14 and 1 <= self.nof_symbols <= 14-self.start_symbol):
            raise ValueError('invalid symbol allocation')
        if not self.dmrs_symbols or tuple(sorted(set(self.dmrs_symbols))) != self.dmrs_symbols:
            raise ValueError('DMRS symbols must be unique and sorted')
        if any(not self.start_symbol <= x < self.start_symbol+self.nof_symbols for x in self.dmrs_symbols):
            raise ValueError('DMRS outside allocation')
        if self.cdm_groups_without_data not in (1, 2):
            raise ValueError('invalid CDM group count')
        if not 0 <= self.rnti <= 65535 or not 0 <= self.n_id <= 1023 or not 0 <= self.dmrs_scrambling_id <= 65535 or self.n_scid not in (0, 1):
            raise ValueError('invalid scrambling identity')
        if self.base_graph not in (1, 2) or self.rv not in range(4) or self.tbs_bits < 8 or self.tbs_bits % 8 or self.tbs_lbrm_bytes < 1:
            raise ValueError('invalid coding parameters')
        if self.dmrs_reference not in ('CRB0', 'PRB0'):
            raise ValueError('invalid DMRS reference')
        if self.direction == 'pusch' and (self.rx_ports != (0,) or self.dmrs_reference != 'CRB0'):
            raise NotImplementedError('PUSCH requires port 0 and CRB0 DMRS reference')
        if self.direction == 'pdsch' and (self.rx_ports or self.dc_position is not None):
            raise ValueError('PDSCH has no RX ports or DC erasure')
        if self.dc_position is not None and not 0 <= self.dc_position < self.grid_n_rb*12:
            raise ValueError('DC outside grid')
        for pattern in self.reserved:
            if not isinstance(pattern,ReservedRE):
                raise TypeError('reserved patterns must be ReservedRE')
            pattern.validate(self.grid_n_rb)
        return self


@dataclass(frozen=True)
class DecoderOptions:
    max_iterations: int = 20
    early_stop: bool = True
    noise_floor: float = 1e-6

    def __post_init__(self):
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError('max_iterations must be positive integer')
        if type(self.early_stop) is not bool or not math.isfinite(self.noise_floor) or self.noise_floor <= 0:
            raise ValueError('invalid decoder options')


@dataclass
class TxResult:
    grid: Any
    stages: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RxResult:
    tb_bytes: Any
    tb_crc_ok: bool
    stages: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
