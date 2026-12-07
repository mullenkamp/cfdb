"""Table: per item, 0.12.1's median and round-to-round spread (max/min, the noise floor), and each candidate's
ratio of medians against 0.12.1."""
import json
import pathlib
import statistics

r = json.loads((pathlib.Path(__file__).parent / 'results.json').read_text())
items = [k for k in r['v0121'][0] if not k.startswith('_cfdb')]
cands = [('cand_staged', 'before review fixes'), ('cand_review', 'with review fixes')]


def fmt(s):
    return f'{s * 1e9:,.0f} ns' if s < 1e-4 else f'{s * 1e3:,.2f} ms'


print('| item | 0.12.1 median | 0.12.1 spread | ' + ' | '.join(label for _, label in cands) + ' |')
print('|---|---|---|' + '---|' * len(cands))
for k in items:
    a = [x[k] for x in r['v0121']]
    ma = statistics.median(a)
    ratios = []
    for b, _ in cands:
        vals = [x[k] for x in r[b]]
        mb = statistics.median(vals)
        ratios.append(f'{mb / ma:.3f} ({(mb - ma) * 1e9:+,.0f} ns)')
    print(f'| {k} | {fmt(ma)} | {max(a) / min(a):.3f} | ' + ' | '.join(ratios) + ' |')
