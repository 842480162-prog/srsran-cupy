"""普通 CP、连续 PRB、type 1 DMRS 的单时隙资源规划。"""

from dataclasses import dataclass

from ..common.backend import xp


@dataclass(frozen=True)
class ResourcePlan:
    data_l: xp.ndarray
    data_k: xp.ndarray
    dmrs_l: xp.ndarray
    dmrs_k: xp.ndarray
    total_bits: int


def _integer(value, lo, hi, field):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError("invalid " + field)
    return value


def plan_resources(cfg):
    """按符号、子载波顺序返回数据坐标，导频坐标按端口分行。

    上行只支持单层，导频坐标按发送端口计。total_bits 包含待解复用的 UCI。
    """
    dl = cfg["direction"] == "pdsch"
    if not dl and cfg["direction"] != "pusch":
        raise ValueError("expected pdsch or pusch")
    if cfg["cp"] != "normal" or cfg["dmrs_type"] != 1:
        raise NotImplementedError("normal CP and type 1 DMRS required")
    qm = {"QPSK": 2, "16QAM": 4, "64QAM": 6, "256QAM": 8}.get(cfg["modulation"])
    if qm is None:
        raise ValueError("invalid modulation")
    layers = _integer(cfg["nof_layers"], 1, 4 if dl else 1, "nof_layers")
    cdm = _integer(cfg["cdm_groups_without_data"], (layers + 1) // 2, 2, "CDM groups")
    width = _integer(cfg["grid_n_rb"], 1, 275, "grid_n_rb")
    bwp = _integer(cfg["bwp_start_rb"], 0, width - 1, "bwp_start_rb")
    size = _integer(cfg["bwp_size_rb"], 1, width - bwp, "bwp_size_rb")
    rb = _integer(cfg["rb_start"], 0, size - 1, "rb_start")
    count = _integer(cfg["rb_count"], 1, size - rb, "rb_count")
    start = _integer(cfg["start_symbol"], 0, 13, "start_symbol")
    end = start + _integer(cfg["nof_symbols"], 1, 14 - start, "nof_symbols")
    symbols = [_integer(s, start, end - 1, "DMRS symbol") for s in cfg["dmrs_symbols"]]
    if not symbols or symbols != sorted(set(symbols)):
        raise ValueError("expected distinct DMRS symbols in increasing order")

    # rb_start 相对 BWP，预留 RE 的 RB 编号和输出的子载波坐标都从 Point A 算起。
    k0 = 12 * (bwp + rb)
    k1 = k0 + 12 * count
    mask = xp.zeros((14, 12 * width), dtype=xp.bool_)
    mask[start:end, k0:k1] = True
    for s in symbols:
        mask[s, k0:k1:(1 if cdm == 2 else 2)] = False
    for pattern in cfg.get("reserved", ()):
        begin = _integer(pattern["rb_begin"], 0, width - 1, "rb_begin")
        stop = _integer(pattern["rb_end"], begin + 1, width, "rb_end")
        step = _integer(pattern["rb_stride"], 1, 275, "rb_stride")
        for s in pattern["symbols"]:
            _integer(s, 0, 13, "reserved symbol")
            for offset in pattern["re_offsets"]:
                _integer(offset, 0, 11, "RE offset")
                mask[s, 12 * begin + offset:12 * stop:12 * step] = False

    # DC 对应的软信息由接收前端擦除，不能在这里删掉位置，否则后续比特都会错位。
    data_l, data_k = (a.astype(xp.int32) for a in xp.nonzero(mask))
    if not data_l.size:
        raise ValueError("empty data allocation")
    pilot_l = xp.repeat(xp.asarray(symbols, dtype=xp.int32), 6 * count)
    even = xp.tile(xp.arange(k0, k1, 2, dtype=xp.int32), len(symbols))
    pilot_k = xp.stack([even + port // 2 for port in range(layers)])
    return ResourcePlan(data_l, data_k, pilot_l, pilot_k, int(data_l.size) * layers * qm)
