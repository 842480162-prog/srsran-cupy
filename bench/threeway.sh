#!/usr/bin/env bash
# Optional: use an EXISTING, trusted lab runner. No original code or checkout is changed.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo 'Usage: bash bench/threeway.sh /absolute/path/to/lab-root' >&2
    exit 2
fi
lab=$(cd "$1" && pwd -P)
project=$(cd "$(dirname "$0")/.." && pwd -P)
upstream=srsRAN_Project-release_25_10
for path in .venv/bin/python tools/run_tests.py tools/cpp/group3/main.cpp tools/cpp/common/bench.h "$upstream/include"; do
    [[ -e "$lab/$path" ]] || { echo "Missing prerequisite: $path" >&2; exit 2; }
done
work=$(mktemp -d "${PWD}/ofdm-threeway.XXXXXXXX")
echo "Temporary lab copy (not for sharing): $work"
ln -s "$lab/.venv" "$work/.venv"
ln -s "$lab/$upstream" "$work/$upstream"
# Copy only the lab's source files, not previously built binaries, caches or results.
mkdir -p "$work/tools/cpp/common" "$work/tools/cpp/group3" "$work/srsran-cupy"
cp "$lab"/tools/*.py "$work/tools/"
cp "$lab"/tools/cpp/common/*.h "$work/tools/cpp/common/"
cp "$lab"/tools/cpp/group3/*.cpp "$work/tools/cpp/group3/"
cp -R "$project/src" "$project/tests" "$work/srsran-cupy/"
cd "$work"
for run in 1 2 3; do
    echo "Round $run / 3"
    .venv/bin/python -B tools/run_tests.py --modules group3 --backend both --warmup 20 --repeats 100
done
.venv/bin/python -I - "$project" <<'PY'
from pathlib import Path
import json
import sys
import zipfile

runs = sorted(Path('bench').glob('*/group3/results.json'))
if len(runs) != 3:
    raise SystemExit('Expected three independent result directories')
project = Path(sys.argv[1])
expected = json.loads((project/'bench/inputs.json').read_text())
archive = Path.cwd().with_suffix('.results.zip')
with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as z:
    for r, path in enumerate(runs, 1):
        for backend in ('cpp', 'numpy', 'cupy'):
            d = json.loads((path.parent/(backend+'.json')).read_text())
            actual = {str(t['parameters'][1])+'_'+t['operation']: t['input_sha256'] for t in d['timings']}
            if (d['status'] != 'PASS' or d['backend'] != backend or actual != expected
                    or len(d['timings']) != 4 or any(len(t['samples_ms']) != 100 for t in d['timings'])):
                raise SystemExit('Unexpected status, samples or input hashes: '+str(path))
            fields = ['status', 'backend', 'timings', 'tests', 'source', 'vectors', 'framework_sha256', 'options']
            result = {k: d[k] for k in fields if k in d}
            if backend == 'cpp':
                result['build'] = {k:v for k,v in d['build'].items() if k in ('binary_sha256','upstream_sha256','compiler','release')}
            z.writestr('R%d/%s.json' % (r, backend), json.dumps(result, indent=2))
    if (project/'BUILD.txt').is_file():
        z.write(project/'BUILD.txt', 'BUILD.txt')
print('PASS:', archive)
PY
