#!/usr/bin/env bash
# Optional: use an EXISTING, trusted lab runner. No original code or checkout is changed.
set -euo pipefail
# Accept the historical lab root or an explicit read-only upstream checkout.
project=$(cd "$(dirname "$0")/.." && pwd -P)
if [[ $# == 1 ]]; then
    lab=$(cd "$1" && pwd -P)
    source "$lab/.venv/bin/activate"
    export SRSRAN_UPSTREAM_ROOT="$lab/srsRAN_Project-release_25_10"
fi
: "${SRSRAN_UPSTREAM_ROOT:?Set SRSRAN_UPSTREAM_ROOT to release_25_10}"
cd "$project"
mkdir -p artifacts
index=$(mktemp artifacts/threeway.XXXXXXXX)
for run in 1 2 3; do
    python -B tools/run_tests.py --modules group3 --backend both --warmup 20 --repeats 100 | tee "$index.$run"
    tail -n 1 "$index.$run" >> "$index"
done
python -I - "$project" "$index" <<'PY'
from pathlib import Path
import json
import sys
import zipfile

index = Path(sys.argv[2])
runs = [Path(row.removeprefix('Report: ')).parent/'group3/results.json' for row in index.read_text().splitlines()]
if len(runs) != 3:
    raise SystemExit('Expected three independent result directories')
project = Path(sys.argv[1])
expected = json.loads((project/'bench/inputs.json').read_text())
archive = Path(str(index)+'.results.zip')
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
