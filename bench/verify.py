"""One command: strict backends, OFDM tests, synchronized A/B, return archive."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def snapshot():
    state = {}
    if shutil.which('nvpmodel'):
        try:
            cmd = subprocess.run(['nvpmodel', '-q'], capture_output=True, text=True, timeout=5)
            state['power_mode'] = cmd.stdout.strip() if cmd.returncode == 0 else 'unavailable'
        except (OSError, subprocess.TimeoutExpired):
            state['power_mode'] = 'unavailable'
    for pattern in ('devices/system/cpu/cpu*/cpufreq/scaling_cur_freq', 'class/devfreq/*gpu*/cur_freq',
                    'class/thermal/thermal_zone*/temp'):
        for f in Path('/sys').glob(pattern):
            try:
                state[str(f)] = int(f.read_text().strip())
            except (OSError, ValueError):
                continue
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='new directory (also creates a sibling ZIP)')
    parser.add_argument('--cpu-only', action='store_true')
    parser.add_argument('--no-graph', action='store_true', help='explicitly skip optional CUDA Graph tests')
    parser.add_argument('--baseline', type=Path, help='offline baseline source')
    args = parser.parse_args()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = (args.output or ROOT/'artifacts'/('ofdm-results-'+stamp)).resolve()
    archive = out.with_name(out.name+'.zip')
    if archive.exists():
        parser.error('output ZIP already exists')
    out.mkdir(parents=True, exist_ok=False)
    status = dict(start_utc=stamp, cpu_only=args.cpu_only, no_graph=args.no_graph,
                  before=snapshot(), checks={}, status='FAIL')
    rev = ROOT/'BUILD.txt'
    if rev.is_file():
        status['commit'] = rev.read_text().strip()
    elif (ROOT/'.git').exists():
        status['commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
        status['modified'] = bool(subprocess.check_output(
            ['git', 'status', '--porcelain', '--', 'src', 'tests', 'bench'], cwd=ROOT))
    status['vectors'] = {f.relative_to(ROOT).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
                         for name in ('ofdm_mod', 'ofdm_dem')
                         for f in sorted((ROOT/'tests/vectors'/name).glob('*.dat'))}
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1')
    env.pop('OFDM_SKIP_GRAPH', None)
    if args.no_graph:
        env['OFDM_SKIP_GRAPH'] = '1'
    try:
        for backend in (['numpy'] if args.cpu_only else ['numpy', 'cupy']):
            env['SRSRAN_CUPY_BACKEND'] = backend
            ab = [str(ROOT/'bench/ofdm_ab.py'), '--backend', backend, '--output', str(out/(backend+'.json')), '--batch']
            baseline = args.baseline or ROOT/'baseline_d0fd0c7.py'
            if args.baseline or baseline.exists():
                ab.extend(['--baseline', str(baseline.resolve())])
            if args.no_graph:
                ab.append('--no-graph')
            for name, cmd in [('vectors', [str(ROOT/'tests/lower_phy/test_ofdm_vectors.py')]),
                              ('unit', [str(ROOT/'tests/lower_phy/test_ofdm.py')]), ('ab', ab)]:
                key = backend+'-'+name
                print('Running', key, flush=True)
                log = out/(key+'.log')
                with log.open('wb') as f:
                    rc = subprocess.call([sys.executable, '-I', '-B', *cmd], cwd=ROOT, env=env,
                                         stdout=f, stderr=subprocess.STDOUT)
                status['checks'][key] = rc
                lines = log.read_text(encoding='utf-8', errors='replace').splitlines()
                print('\n'.join(lines[-(20 if rc or name == 'ab' else 3):]), flush=True)
                if rc:
                    raise SystemExit('%s failed (exit %d)' % (key, rc))
        status['status'] = 'CPU_ONLY_PASS' if args.cpu_only else 'PASS'
    finally:
        status['after'] = snapshot()
        status['files_sha256'] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.iterdir()}
        (out/'status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
        with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as z:
            for f in sorted(out.iterdir()):
                z.write(f, f.name)
        print(status['status'], archive, flush=True)


if __name__ == '__main__':
    main()
