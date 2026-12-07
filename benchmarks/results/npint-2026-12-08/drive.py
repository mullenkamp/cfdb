"""Alternate the builds for ROUNDS rounds (rotating the order each round); write all passes to results.json."""
import json
import os
import pathlib
import subprocess
import sys

here = pathlib.Path(__file__).parent
python = sys.argv[1]
fix = sys.argv[2]
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 5
builds = ['v0121', 'cand_staged', 'cand_review']

out = {b: [] for b in builds}
for r in range(rounds):
    order = builds[r % len(builds) :] + builds[: r % len(builds)]
    for b in order:
        env = dict(os.environ, PYTHONPATH=str(here / b), PYTHONDONTWRITEBYTECODE='1')
        res = subprocess.run(
            [python, '-W', 'ignore', str(here / 'bench.py'), fix], env=env, capture_output=True, text=True, timeout=600
        )
        if res.returncode != 0:
            sys.exit(f'{b} round {r} failed:\n{res.stderr[-3000:]}')
        rec = json.loads(res.stdout.strip().splitlines()[-1])
        expected = str(here / b / 'cfdb' / '__init__.py')
        if rec['_cfdb_file'] != expected:
            sys.exit(f'{b} imported the wrong cfdb: {rec["_cfdb_file"]}')
        out[b].append(rec)
        print(f'round {r} {b} done', flush=True)

(here / 'results.json').write_text(json.dumps(out, indent=1))
