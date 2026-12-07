"""Standard benchmarks/ suite A/B: 0.12.1 against the final candidate, alternating, ROUNDS rounds per tier.
Per operation: the median over rounds of each pass's `min`, the ratio, and 0.12.1's own spread (max/min)."""
import json
import os
import pathlib
import statistics
import subprocess
import sys

here = pathlib.Path(__file__).parent
python, rounds = sys.argv[1], int(sys.argv[2])
tiers = ['small', 'medium']
builds = ['v0121', 'cand_final']
runs = {t: {b: [] for b in builds} for t in tiers}
for t in tiers:
    for r in range(rounds):
        for b in builds if r % 2 == 0 else builds[::-1]:
            out = here / f'std_{t}_{b}_{r}.json'
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=f'{here / b}:{here / "stdbench"}')
            p = subprocess.run([python, '-W', 'ignore', '-m', 'benchmarks.run_benchmarks', '--tier', t, '--backends',
                                'cfdb', '--output-json', str(out)], cwd=here / 'stdbench', env=env,
                               capture_output=True, text=True, timeout=600)
            if p.returncode:
                sys.exit(p.stderr[-2000:])
            check = subprocess.run([python, '-c', 'import cfdb; print(cfdb.__file__, cfdb.__version__)'], env=env,
                                   capture_output=True, text=True).stdout.strip()
            assert check.startswith(str(here / b)), check
            runs[t][b].append(json.loads(out.read_text())[t]['cfdb'])

for t in tiers:
    print(f'\n{t}\n| operation | 0.12.1 median | candidate / 0.12.1 | 0.12.1 spread |\n|---|---|---|---|')
    for op in runs[t]['v0121'][0]:
        if not isinstance(runs[t]['v0121'][0][op], dict):
            continue
        a = [x[op]['min'] for x in runs[t]['v0121']]
        c = [x[op]['min'] for x in runs[t]['cand_final']]
        ma, mc = statistics.median(a), statistics.median(c)
        print(f'| {op} | {ma * 1e3:.3f} ms | {mc / ma:.3f} | {max(a) / min(a):.3f} |')
