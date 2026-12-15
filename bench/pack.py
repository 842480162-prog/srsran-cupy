"""Build a self-contained source+vector test kit from a committed revision."""
import argparse
import hashlib
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
BASE = 'd0fd0c7bdd457ccd4899565f77312fa30ce024ca'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    head = git('rev-parse', 'HEAD').decode().strip()
    paths = git('ls-tree', '-r', '--name-only', head, '--',  'src/srsran_cupy/__init__.py',
                'src/srsran_cupy/common', 'src/srsran_cupy/lower_phy', 'tests/lower_phy',
                'tests/vectors/ofdm_mod', 'tests/vectors/ofdm_dem', 'tests/vectors/lower_phy.json',
                'bench/ofdm_ab.py', 'bench/verify.py', 'bench/inputs.json',
                'docs/ofdm.md', 'LICENSE', 'README.md').decode().splitlines()
    entries = {'BUILD.txt': (head+'\n').encode(),
               'baseline_d0fd0c7.py': git('show', BASE+':src/srsran_cupy/lower_phy/ofdm.py')}
    index = []
    with ZipFile(args.output, 'x', ZIP_DEFLATED) as z:
        for name in sorted(paths + list(entries)):
            data = entries[name] if name in entries else git('show', head+':'+name)
            z.writestr('ofdm-retest/'+name, data)
            index.append(hashlib.sha256(data).hexdigest()+'  '+name+'\n')
        z.writestr('ofdm-retest/SHA256SUMS', ''.join(index))
    print(head, args.output, hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
