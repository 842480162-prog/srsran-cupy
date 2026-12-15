"""独立重算 TB CRC，并对照原始上游网格、载荷和 UCI。"""

import math
import numpy as np

SPARSE = np.dtype([("p", "u1"), ("l", "u1"), ("k", "<u2"), ("v", "<c8")])
LIMIT = math.sqrt(2) / 256


def check(cond, what):
    if not cond:
        raise ValueError(what)


def sparse(raw, shape):
    a = np.frombuffer(raw, dtype=SPARSE)
    p, l, k = (a[n].astype(np.int64) for n in ("p", "l", "k"))
    check(
        len(np.unique(np.ravel_multi_index((p, l, k), shape))) == len(a),
        "duplicate grid coordinates",
    )
    check(np.all(np.isfinite(a["v"])) and np.all(a["v"] != 0), "invalid reference grid")
    grid = np.zeros(shape, dtype=np.complex64)
    grid[p, l, k] = a["v"]
    return grid


def crc_bits(tb):
    # Independent CPU checker for packed MSB-first TB only, not used to decode.
    w, poly = (16, 0x1021) if len(tb) * 8 <= 3824 else (24, 0x864CFB)
    r = 0
    for x in tb.tobytes():
        r ^= x << (w - 8)
        for _ in range(8):
            r = ((r << 1) ^ (poly if (r >> (w - 1)) else 0)) & ((1 << w) - 1)
    return np.unpackbits(np.frombuffer(r.to_bytes(w // 8, "big"), np.uint8))


def compare(d, cfg, x, y, a, diag):
    tb = a["tb_bytes"]
    checks = {
        "tb_representation": tb.dtype == np.uint8 and tb.shape == (cfg["tbs_bits"] // 8,),
        "bits_msb": np.array_equal(np.unpackbits(tb), a["tb_bits"]),
        "crc_independent": np.array_equal(crc_bits(tb), a["tb_crc_bits"])
        and np.array_equal(np.r_[a["tb_bits"], a["tb_crc_bits"]], a["tb_with_crc"]),
    }
    metrics = {"tb_bytes": int(tb.size)}
    if d == "pdsch":
        checks["explicit_unit_matrix"] = np.array_equal(
            a["precoding_weights"], np.eye(cfg["nof_layers"])
        )
        checks.update(
            input_equal=np.array_equal(tb, x),
            output_binding=np.array_equal(a["output"], a["grid_complex64"]),
        )
        for name, key in (("complex64", "output"), ("bf16", "grid_bf16_compatible")):
            v = a[key]
            check(v.shape == y.shape and v.dtype == np.complex64, "grid layout")
            e = float(np.max(np.abs(v - y)))
            masked = int(np.count_nonzero(v[y == 0]))
            metrics[name + "_max_error"] = e
            metrics[name + "_unexpected_re"] = masked
            checks[name + "_strict_error"] = e < LIMIT
            checks[name + "_support"] = masked == 0 and np.array_equal(v != 0, y != 0)
        metrics["occupied_re"] = int(np.count_nonzero(y))
        metrics["G"] = int(a["rate_matched_bits"].size)
    else:
        checks.update(
            input_equal=np.array_equal(x, a["input_grid"]),
            tb_crc_ok=diag["coding"]["tb_crc_ok"] is True,
            output_binding=np.array_equal(tb, a["output"]),
        )
        for key, ref in zip(("tb_bytes", "harq", "csi1", "csi2"), y):
            v = a[key]
            check(v.shape == ref.shape and v.dtype == np.uint8, "payload layout " + key)
            checks[key + "_equal"] = np.array_equal(v, ref)
            if key == "tb_bytes":
                metrics["tb_bit_errors"] = int(np.unpackbits(v ^ ref).sum())
            else:
                metrics[key + "_bits"] = int(v.size)
                metrics[key + "_errors"] = int(np.count_nonzero(v != ref))
                checks[key + "_status"] = diag["uci"]["status"][key] == (
                    "valid" if ref.size else "unknown"
                )
        sinr = float(diag["front"]["sinr_db"])
        metrics.update(sinr_db=sinr, G_ulsch=diag["G_ulsch"], G_total=diag["G_total"])
        checks["sinr_normal"] = math.isfinite(sinr) and abs(sinr) >= np.finfo(np.float32).tiny
    return {
        "passed": all(checks.values()),
        "checks": {k: bool(v) for k, v in checks.items()},
        "metrics": metrics,
    }
