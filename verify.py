"""Check the separately distributed experimental records."""

import csv
from pathlib import Path
from collections import defaultdict
from statistics import mean
import sys

if not __debug__:
    raise RuntimeError('These checks need assertions. Run without -O.')
if len(sys.argv) != 2:
    raise SystemExit('Supply the path to the extracted research data directory.')
root = Path(sys.argv[1])

def load(n):
    with (root / (n + '.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def metric(r):
    return [float(r[x]) for x in ('ACC', 'NMI', 'ARI')]

def avg(x):
    return [mean(c) for c in zip(*x)]

def check(a, b):
    assert len(a) == len(b) and max((abs(x - y) for (x, y) in zip(a, b))) < 0.005001, (a, b)

def select(r, method, keys):
    return avg([avg(r[k, method]) for k in keys])

def show(n, t):
    print(n, ' / '.join(('%.2f' % v for v in t)))
sets = [x['dataset'] for x in load('inputs')]
keys = sets[:21]
records = defaultdict(list)
for r in load('spectral'):
    records[r['dataset'], r['method']].append(metric(r))
for (seq, m, targets) in [(sets[:6] + sets[-2:], 'Proposed', [76.86, 76.11]), (sets[:6] + sets[-2:], 'Start', [76.34, 74.91]), (['ORL', 'BBCsport', 'Prokaryotic', 'WebKB', '100Leaves'], 'Proposed', [86.47, 77.58, 73.67])]:
    a = select(records, m, seq)[:len(targets)]
    check(a, targets)
    show('Published comparison panel, ' + m, a)

def delta(r):
    out = []
    for key in keys:
        (a, b) = [avg(r[key, x]) for x in ('Proposed', 'Uncorrected')]
        out.append([u - v for (u, v) in zip(a, b)])
    return out
dd = delta(records)
check(avg(dd), [0.32, 0.59, 0.72])
assert [sum((v > 1e-09 for v in vv)) for vv in zip(*dd)] == [12, 15, 14]
show('Correction gains, spectral', avg(dd))
assert min((mean((z[1] for (i, z) in enumerate(dd) if i != j)) for j in range(21))) > 0.365
init = {(r['dataset'], int(r['seed']), r['start'], r['method'], int(r['misaligned'])): r for r in load('initializations')}
assert len(init) == 6720

def pairs(starts, mis=0, num=10):
    results = defaultdict(list)
    for (n, name) in enumerate(keys):
        for m in ['Proposed', 'Uncorrected', 'Feature only', 'Additive'] + ([] if mis else ['Uniform', 'Walk only']):
            for i in range(num):
                (a, b) = [init[name, 801 + 2 * i + j, t, m, mis] for (j, t) in enumerate(starts)]
                choice = b if float(b['J']) > float(a['J']) else a
                results[name, m].append(metric(choice))
    return results
for (starts, target) in [('RR', [66.59, 60.27, 51.37]), ('FF', [66.51, 61.05, 51.29]), ('FR', [68.19, 61.78, 52.66]), ('RF', [68.3, 61.83, 52.69])]:
    res = pairs(starts)
    t = select(res, 'Proposed', keys)
    show(starts, t)
    check(t, target)
check(avg(delta(res)), [0.31, 0.61, 0.83])
check(select(res, 'Proposed', ['ORL', 'BBCsport', 'Prokaryotic', 'WebKB', '100Leaves']), [86.86, 79.59, 74.57])
for (mis, t) in enumerate([[68.27, 61.87, 52.68], [65.32, 56.4, 47.85]]):
    check(select(pairs('RF', mis, 5), 'Proposed', keys), t)
rr = load('sensitivity')
assert len(rr) == 480
for (tau, t) in zip([0.25, 0.5, 1], [[72.5, 67.36, 59.06], [72.52, 67.11, 59.13], [72.28, 66.62, 58.55]]):
    a = avg([metric(r) for r in rr if float(r['tau']) == tau and r['method'] == 'Proposed'])
    check(a, t)
    show('tau %g' % tau, a)
for (name, t) in [('Scene-15', 92.3), ('Reuters', 99.8)]:
    a = defaultdict(list)
    for r in load('objectives'):
        if r['dataset'] == name:
            a[int(r['seed'])].append(float(r['J']))
    assert len(a) == 20
    gain = mean((100 * (v[min(5, len(v) - 1)] - v[0]) / (v[-1] - v[0]) for v in a.values()))
    assert abs(gain - t) < 0.05
    print(name, '%.1f%% by iteration 5' % gain)
for (n, w) in [('82', 1.996), ('32', 1.692)]:
    z = [r for r in load('neighbors') if r['query'] == n]
    assert len(z) == 12 and sum((int(r['same']) for r in z)) == 7
    assert abs((0.5 + 7 / 12) / (0.5 + (int(z[0]['size']) - 1) / 164) - w) < 0.0005
print('All checks passed.')
