"""Run the 25+25 srsRAN OFDM modulator/demodulator vectors.  python tests/lower_phy/test_ofdm_vectors.py"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from srsran_cupy.lower_phy import GPU, OfdmDemodulator, OfdmModulator, to_host  # noqa: E402

VEC = ROOT / "tests" / "vectors"
ENTRY = np.dtype([("port", "u1"), ("symbol", "u1"), ("sc", "<u2"), ("v", "<c8")])
# numerology, bw_rb, dft, cp, scale, f0, port, slot
MOD = [(0,12,256,'NORMAL',0.81158,2740100000,13,0),(0,24,512,'NORMAL',0.67645,2196700000,7,0),(0,48,1024,'NORMAL',0.356,1552000000,1,0),(0,96,2048,'NORMAL',0.93184,97900000,10,0),(0,192,4096,'NORMAL',0.87523,1424700000,1,0),(1,12,256,'NORMAL',-0.77438,2686500000,9,0),(1,24,512,'NORMAL',-0.47474,293200000,8,0),(1,48,1024,'NORMAL',0.27046,1607000000,9,1),(1,96,2048,'NORMAL',0.17815,1462800000,15,1),(1,192,4096,'NORMAL',-0.54681,619800000,1,1),(2,12,256,'NORMAL',-0.4685,1773500000,6,3),(2,12,256,'EXTENDED',0.73538,837900000,1,2),(2,24,512,'NORMAL',0.25911,833300000,11,3),(2,24,512,'EXTENDED',-0.98178,1502400000,2,3),(2,48,1024,'NORMAL',-0.14768,2527000000,1,3),(2,48,1024,'EXTENDED',-0.12453,383700000,9,2),(2,96,2048,'NORMAL',-0.89705,2318900000,9,1),(2,96,2048,'EXTENDED',-0.93258,2059300000,14,3),(2,192,4096,'NORMAL',-0.10732,76300000,5,1),(2,192,4096,'EXTENDED',-0.82195,605900000,3,2),(3,12,256,'NORMAL',-0.12962,965500000,12,5),(3,24,512,'NORMAL',-0.64413,2770200000,5,2),(3,48,1024,'NORMAL',-0.64012,622100000,9,2),(3,96,2048,'NORMAL',-0.91491,253100000,6,2),(3,192,4096,'NORMAL',0.73052,2633100000,10,6)]
# numerology, bw_rb, dft, cp, window_offset, scale, f0, port, slot
DEM = [(0,12,256,'NORMAL',1,0.81158,2740100000,13,0),(0,24,512,'NORMAL',11,-0.71789,2073200000,13,0),(0,48,1024,'NORMAL',34,0.034698,2558500000,8,0),(0,96,2048,'NORMAL',56,-0.33197,2364100000,0,0),(0,192,4096,'NORMAL',87,0.45209,371700000,1,0),(1,12,256,'NORMAL',2,-0.97497,377600000,1,1),(1,24,512,'NORMAL',14,-0.61155,2883600000,2,0),(1,48,1024,'NORMAL',18,-0.65414,1498600000,0,1),(1,96,2048,'NORMAL',39,0.56578,1344000000,1,0),(1,192,4096,'NORMAL',129,0.45813,1570600000,4,1),(2,12,256,'NORMAL',8,0.2897,11800000,6,1),(2,12,256,'EXTENDED',2,-0.045445,2801600000,8,0),(2,24,512,'NORMAL',10,-0.10515,2156600000,12,3),(2,24,512,'EXTENDED',17,0.14064,432600000,12,2),(2,48,1024,'NORMAL',6,0.71586,1187300000,7,3),(2,48,1024,'EXTENDED',7,-0.36905,257300000,8,2),(2,96,2048,'NORMAL',10,-0.034334,14600000,12,2),(2,96,2048,'EXTENDED',9,-0.24786,587300000,5,1),(2,192,4096,'NORMAL',138,0.79273,409800000,11,0),(2,192,4096,'EXTENDED',129,-0.5615,2965400000,8,3),(3,12,256,'NORMAL',8,-0.20632,1101900000,4,1),(3,24,512,'NORMAL',8,-0.52499,2907500000,2,4),(3,48,1024,'NORMAL',18,0.34035,2073300000,9,7),(3,96,2048,'NORMAL',43,0.90053,2675800000,8,1),(3,192,4096,'NORMAL',132,0.9089,1736000000,14,4)]


def bf16(a):
    """Round float32 parts to bfloat16 (srsRAN stores grids as cbf16)."""
    f = np.ascontiguousarray(a, dtype=np.complex64).view(np.float32)
    u = f.view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32)
    return u.view(np.float32).view(np.complex64)


def check_grid(entries, port, codec):
    size = codec.nsymb * codec.nsubc
    if (entries.size != size or not np.all(entries['port'] == port)
            or np.any(entries['symbol'] >= codec.nsymb) or np.any(entries['sc'] >= codec.nsubc)
            or np.unique(entries['symbol'].astype(np.int64) * codec.nsubc + entries['sc']).size != size):
        raise ValueError('invalid port, missing, duplicate or out-of-range RE')


def run_mod():
    ok = 0
    for i, (mu, rb, N, cp, sc, f0, port, slot) in enumerate(MOD):
        e = np.fromfile(VEC / "ofdm_mod" / f"ofdm_modulator_test_input{i}.dat", dtype=ENTRY)
        ref = np.fromfile(VEC / "ofdm_mod" / f"ofdm_modulator_test_output{i}.dat", dtype="<c8")
        m = OfdmModulator(mu, rb, N, cp, sc, f0)
        grid = np.zeros((m.nsymb, m.nsubc), np.complex64)
        check_grid(e, port, m)
        grid[e["symbol"], e["sc"]] = e["v"]
        out = to_host(m.modulate_slot(bf16(grid), slot))
        tol = max(np.abs(ref).max() / 4096, 1e-6)
        lm = out.size == ref.size
        err = float(np.abs(out - ref).max()) if lm else float("inf")
        p = lm and err < tol
        ok += p
        print(f"MOD [{i:2d}] mu={mu} RB={rb:3d} N={N:4d} {cp:8s} len={out.size}/{ref.size} err={err:.2e} tol={tol:.2e} {'PASS' if p else 'FAIL'}")
    return ok


def run_dem():
    ok = 0
    for i, (mu, rb, N, cp, wo, sc, f0, port, slot) in enumerate(DEM):
        x = np.fromfile(VEC / "ofdm_dem" / f"ofdm_demodulator_test_input{i}.dat", dtype="<c8")
        ref = np.fromfile(VEC / "ofdm_dem" / f"ofdm_demodulator_test_output{i}.dat", dtype=ENTRY)
        d = OfdmDemodulator(mu, rb, N, cp, sc, f0, window_offset=wo)
        n = d.get_slot_size(slot)
        check_grid(ref, port, d)
        g = to_host(d.demodulate_slot(x, slot))
        exp = np.zeros_like(g)
        exp[ref["symbol"], ref["sc"]] = ref["v"]
        tol = max(np.abs(exp).max() / 4096, 1e-5)
        err = float(np.abs(g - exp).max())
        p = x.size == n and ref.size == g.size and err < tol
        ok += p
        print(f"DEM [{i:2d}] mu={mu} RB={rb:3d} N={N:4d} {cp:8s} samp={x.size}/{n} RE={ref.size}/{g.size} err={err:.2e} tol={tol:.2e} {'PASS' if p else 'FAIL'}")
    return ok


if __name__ == "__main__":
    print("backend:", "CuPy" if GPU else "NumPy")
    a, b = run_mod(), run_dem()
    print(f"modulator {a}/{len(MOD)}  demodulator {b}/{len(DEM)}")
    sys.exit(0 if a == len(MOD) and b == len(DEM) else 1)


def test_modulation_vectors():
    assert run_mod() == len(MOD) == 25


def test_demodulation_vectors():
    assert run_dem() == len(DEM) == 25
