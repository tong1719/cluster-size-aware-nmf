"""Check the separately distributed experimental records."""

import csv, hashlib, math
from pathlib import Path
from statistics import mean
import sys

if not __debug__:
    raise RuntimeError('These checks need assertions. Run without -O.')
if len(sys.argv) != 2:
    raise SystemExit('Supply the path to the extracted research data directory.')
root = Path(sys.argv[1])
for row in (root / 'SHA256.txt').read_text().splitlines():
    (expected, f) = row.split('  ', 1)
    assert hashlib.sha256((root / f).read_bytes()).hexdigest() == expected, f

def read(file):
    with (root / (file + '.csv')).open(encoding='utf8', newline='') as fp:
        return list(csv.DictReader(fp))

def m(rows, key):
    return mean((float(r[key]) for r in rows))

def ck(x, y, d=2):
    assert abs(x - y) < 0.5 * 10 ** (-d) + 1e-10, (x, y)
actions = read('assignment_changes')
assert len(actions) == 840
for (mode, targets) in [('graph', [1.42, 1.11]), ('feature', [2.18, 1.76])]:
    g = [r for r in actions if r['init'] == mode]
    for (key, target) in zip(['change', 'denominator'], targets):
        ck(m(g, key), target)
    assert sum((m([r for r in g if r['name'] == n], 'corrected_small') > m([r for r in g if r['name'] == n], 'raw_small') for n in set((r['name'] for r in g)))) == 16
im = read('imbalance')
for (name, acc, mac) in [('WebKB', 0.77, -2.19), ('Handwritten', 1.27, 0.3)]:
    g = [r for r in im if r['arm'] == name and int(r['ratio']) > 1]
    assert len(g) == 120
    ck(m(g, 'ACC'), acc)
    ck(m(g, 'macro'), mac)
key = lambda r: (int(r['ratio']), float(r['level']), int(r['rep']))
a = {key(r): r for r in im if r['arm'] == 'B' and int(r['ratio']) > 1 and (float(r['level']) > 0)}
b = {key(r): r for r in read('majority_pairs')}
assert len(a) == 480 and a.keys() == b.keys()
neg = [i for i in a if float(a[i]['macro']) < -1e-09]
assert len(neg) == 147 and sum((int(b[i]['together_full']) < int(b[i]['together_pooled']) for i in neg)) == 130
ck(m(a.values(), 'macro'), -0.86)
rr = read('extra_scores')
assert len(rr) == 4496
for (panel, arm, val) in [('stress', 'full', 60.53), ('pilot', 'full', 67.13), ('pilot', 'shuffle', 53.36), ('graph', 'FR', 60.59), ('secondary', 'one', 66.48)]:
    ck(m([r for r in rr if r['panel'] == panel and r['method'] == arm], 'NMI'), val)
print('File integrity, assignment changes, ablations and imbalance summaries verified.')
import runpy
runpy.run_path(str(Path(__file__).with_name('verify.py')), run_name='__main__')
