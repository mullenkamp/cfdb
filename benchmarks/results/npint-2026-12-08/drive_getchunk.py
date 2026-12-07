"""Alternate v0121, cand_inline and cand_inline_noA on bench_getchunk.py; print median ratios and 0.12.1 spread."""
import json
import os
import pathlib
import statistics
import subprocess
import sys

here = pathlib.Path(__file__).parent
python, fix, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3])
builds = ['v0121', 'cand_inline', 'cand_inline_noA']
out = {b: [] for b in builds}
for r in range(rounds):
    for b in builds[r % 3 :] + builds[: r % 3]:
        env = dict(os.environ, PYTHONPATH=str(here / b), PYTHONDONTWRITEBYTECODE='1')
        p = subprocess.run([python, '-W', 'ignore', str(here / 'bench_getchunk.py'), fix], env=env,
                           capture_output=True, text=True, timeout=300)
        if p.returncode:
            sys.exit(p.stderr[-2000:])
        rec = json.loads(p.stdout.strip().splitlines()[-1])
        assert rec['_cfdb_file'] == str(here / b / 'cfdb' / '__init__.py'), rec['_cfdb_file']
        out[b].append(rec)

for k in [k for k in out['v0121'][0] if not k.startswith('_')]:
    a = [x[k] for x in out['v0121']]
    ma = statistics.median(a)
    cells = [f'{b}: {statistics.median([x[k] for x in out[b]]) / ma:.3f}' for b in builds[1:]]
    print(f'{k}: 0.12.1 median {ma * 1e9:,.0f} ns, spread {max(a) / min(a):.3f} | ' + ' | '.join(cells))
