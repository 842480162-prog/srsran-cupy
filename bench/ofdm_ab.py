"""Synchronized OFDM A/B. Old module must match the pinned public git blob."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = 'd0fd0c7bdd457ccd4899565f77312fa30ce024ca'
BLOB = 'c665b7deebc7040db82eec613fd1489f7b851de8b5dc7cceb2570ecef0388955'
# Historical group3 inputs, verified against the original three-way run.
DIGESTS = json.loads((ROOT/'bench/inputs.json').read_text(encoding='utf-8'))


def baseline(path):
    if path:
        raw = path.read_bytes().replace(b'\r\n', b'\n')
    else:
        raw = subprocess.check_output(['git', 'show', BASE+':src/srsran_cupy/lower_phy/ofdm.py'], cwd=ROOT)
    if hashlib.sha256(raw).hexdigest() != BLOB:
        raise ValueError('baseline must match the pinned d0fd0c7 OFDM implementation')
    # No other files from the baseline are loaded: A and B use the same backend.
    name = 'srsran_cupy.lower_phy._baseline'
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader=None))
    exec(compile(raw, 'pinned_ofdm_d0fd0c7.py', 'exec'), module.__dict__)
    return module


def workloads():
    rng = np.random.default_rng(3003)
    for rb, n, idx in [(24, 512, 6), (192, 4096, 9)]:
        shape = (14, rb*12)
        grid = (rng.standard_normal(shape) + 1j*rng.standard_normal(shape)).astype('<c8')
        words = grid.view('<u4')
        words[:] = (words + 32767 + ((words >> 16) & 1)) & 0xffff0000
        wave = np.fromfile(ROOT/'tests/vectors/ofdm_dem'/('ofdm_demodulator_test_input%d.dat' % idx), '<c8')
        for op, x in [('modulate', grid), ('demodulate', wave)]:
            tag = '%d_%s' % (n, op)
            if hashlib.sha256(x.tobytes()).hexdigest() != DIGESTS[tag]:
                raise ValueError('input fingerprint mismatch: '+tag)
            yield tag, op, n, rb, x


def make(module, op, n, rb):
    if op == 'modulate':
        return module.OfdmModulator(1, rb, n, center_freq_hz=3.5e9)
    return module.OfdmDemodulator(1, rb, n, scale=1/n, center_freq_hz=3.5e9)


def summarize(samples):
    p = np.percentile(samples, [50, 95, 99])
    return dict(median_ms=float(p[0]), p95_ms=float(p[1]), p99_ms=float(p[2]),
                max_ms=max(samples), samples_ms=samples)


def measure(fn, sync, warmup, repeats):
    for _ in range(warmup):
        fn()
    sync()
    samples = []
    for _ in range(repeats):
        begin = perf_counter_ns()
        y = fn()
        sync()
        samples.append((perf_counter_ns()-begin)*1e-6)
        del y
    return summarize(samples)


def run(args, old, new, backend):
    xp, host = backend.xp, backend.to_host
    if xp.__name__ != args.backend:
        raise RuntimeError('wrong backend')
    sync = xp.cuda.get_current_stream().synchronize if backend.GPU else lambda: None
    meta = dict(backend=xp.__name__, numpy=np.__version__, python=platform.python_version(),
                platform=platform.system()+'-'+platform.machine(), baseline=BASE,
                warmup=args.warmup, repeats=args.repeats, rounds=args.rounds,
                config=dict(mu=1, slot=0, cp='NORMAL', tx_scale=1, rx_scale='1/N',
                            center_freq_hz=3500000000, window_offset=0),
                source_sha256={str(p.relative_to(ROOT).as_posix()): hashlib.sha256(p.read_bytes()).hexdigest()
                               for folder in ('common', 'lower_phy')
                               for p in sorted((ROOT/'src/srsran_cupy'/folder).rglob('*.py'))},
                bench_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if backend.GPU:
        dev = xp.cuda.Device()
        props = xp.cuda.runtime.getDeviceProperties(dev.id)
        name = props.get('name', 'unknown')
        meta.update(cupy=xp.__version__, capability=dev.compute_capability,
                    device=name.decode() if isinstance(name, bytes) else str(name),
                    runtime=xp.cuda.runtime.runtimeGetVersion(),
                    driver=xp.cuda.runtime.driverGetVersion())
    result = dict(meta=meta, cases={})
    for tag, op, n, rb, x in workloads():
        a, b = (make(module, op, n, rb) for module in (old, new))
        data = xp.asarray(x)
        fa, fb = (getattr(block, op+'_slot') for block in (a, b))
        expected = host(fa(data, 0))
        tol = max(float(abs(expected).max())/4096, 1e-6 if op == 'modulate' else 1e-5)
        trials = {'old': lambda: fa(data, 0), 'new': lambda: fb(data, 0)}
        case = result['cases'][tag] = dict(input_sha256=DIGESTS[tag], shape=list(data.shape),
                                          tolerance=tol, errors={}, rounds=[])
        if backend.GPU and not args.no_graph:
            if hasattr(xp.cuda.Stream, 'begin_capture') and hasattr(xp.cuda.Stream, 'end_capture'):
                graph = b.capture_slot(0)
                trials['graph'] = lambda: graph.replay(data)
            else:
                case['graph_unavailable'] = 'CuPy stream capture API missing'
        if args.batch:
            # Real batched work: two slots and two ports, not 4 replays of one slot.
            # mu=1 makes both lengths equal; phases may differ across the slots.
            other = host(fa(data, 1))
            if op == 'modulate':
                batch = xp.broadcast_to(data, (2, 2) + data.shape).copy()
                batch_ref = np.tile(np.concatenate((expected, other)), (2, 1))
                trials['batch_2x2'] = lambda: b.modulate_batch(batch, 0)
            else:
                batch = xp.tile(data, (2, 2))
                batch_ref = np.repeat(np.stack((expected, other))[:, None], 2, axis=1)
                trials['batch_2x2'] = lambda: b.demodulate_batch(batch, 2, 0)
        for name, fn in trials.items():
            ref = batch_ref if name == 'batch_2x2' else expected
            y = fn()
            if not isinstance(y, xp.ndarray) or y.shape != ref.shape or y.dtype != xp.complex64:
                raise ValueError('bad output shape, backend or dtype: '+tag+' '+name)
            err = float(abs(host(y)-ref).max())
            if not err < tol:
                raise ValueError('%s %s error %g >= %g' % (tag, name, err, tol))
            case['errors'][name] = err
        for r in range(args.rounds):
            order = list(trials)
            if r % 2:
                order.reverse()
            case['rounds'].append({name: measure(trials[name], sync, args.warmup, args.repeats)
                                   for name in order})
        for name in trials:
            pooled = [v for rd in case['rounds'] for v in rd[name]['samples_ms']]
            summary = summarize(pooled)
            del summary['samples_ms']
            case.setdefault('pooled', {})[name] = summary
            print('%s %s %s median=%.6f p95=%.6f ms' % (args.backend, tag, name,
                                                        summary['median_ms'], summary['p95_ms']))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['cupy', 'numpy'], required=True)
    p.add_argument('--baseline', type=Path, help='offline d0fd0c7 ofdm.py (default: git show)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--repeats', type=int, default=100)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--batch', action='store_true')
    p.add_argument('--no-graph', action='store_true')
    args = p.parse_args()
    if min(args.warmup, args.repeats, args.rounds) <= 0 or args.output.exists():
        p.error('positive counts and an unused output path are required')
    os.environ['SRSRAN_CUPY_BACKEND'] = args.backend
    sys.path.insert(0, str(ROOT/'src'))
    from srsran_cupy.common import backend
    from srsran_cupy.lower_phy import ofdm
    old = baseline(args.baseline)
    if backend.GPU:
        with backend.xp.cuda.Stream(non_blocking=True):
            result = run(args, old, ofdm, backend)
    else:
        result = run(args, old, ofdm, backend)
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
