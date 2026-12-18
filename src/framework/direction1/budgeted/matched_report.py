"""Paired dense random controls. Append only after the main report is rendered."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .report import STATUS, WIDTHS, average, metrics, require


def _index(rows, name):
    result = {}
    for r in rows:
        key = (r[name], r['width'], r['seed'])
        require(r['k'] == 0 and key not in result, 'Duplicate or sparse dense control')
        result[key] = r
    return result


def _format(rows, key, scale=1):
    avg, sd = average(rows, key)
    return f'{scale*avg:.2f} ± {scale*sd:.2f}'


def append(raw, bundle):
    methods = ('SAE', 'TC', 'JOINT')
    base = json.loads((raw / 'records.json').read_text())
    learned = _index((r for r in base if r['method'] in methods and r['k'] == 0), 'method')
    random = _index(json.loads((raw / 'matched.json').read_text()), 'matches')
    seeds = sorted({seed for _, _, seed in learned})
    require(len(seeds) == 5 and learned.keys() == random.keys() ==
            {(m, d, s) for m in methods for d in WIDTHS for s in seeds}, 'Dense control pairing')
    heading = '## Dense random projections matched for activity'
    summary = bundle / 'SUMMARY.md'
    table = bundle / 'metrics.csv'
    require(heading not in summary.read_text(), 'Supplement already included')
    lines = ['', heading, '',
             'Each random ReLU control is paired with a learned ReLU encoder of the same width and seed. '
             'The shared bias uses the first 8,192 TRAIN inputs to match the learned mean number of active units. '
             'Each pair shows learned then random L0. Drift counts WIDTH differences greater than 10% of width. '
             'The remaining columns describe the random control alone. Oracle scores use one-to-one matching. '
             'Fresh accuracy uses the TUNE-selected affine route. Values are means ± sample SD over five seeds. '
             'Width 512 is diagnostic only. The original figures retain their original random references.', '',
             '| Target | Width | TRAIN L0 | WIDTH L0 | Drift | L1 (%) | L2 (%) | Fresh (%) | Linear status |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    groups = {}
    for m in methods:
        for d in WIDTHS:
            targets = [learned[m, d, seed] for seed in seeds]
            rows = [random[m, d, seed] for seed in seeds]
            status = rows[0]['linear_status']
            require(status in STATUS and all(r['linear_status'] == status for r in rows), 'Linear status')
            for r in rows:
                require(r['method'] == 'Random' and r['macs'] == 27*d, 'Random control identity')
                r['matched_l1'] = r['l1']['matched']
                r['matched_l2'] = r['l2']['matched']
            groups[m, d] = rows
            for r, t in zip(rows, targets, strict=True):
                require(r['target_l0'] == t['l0'] and
                        r['activity_drift'] == (abs(r['l0'] - t['l0']) > .1*d), 'Activity pairing')
            enc = [r['encoder'] for r in rows]
            values = [_format(enc, 'requested') + ' / ' + _format(enc, 'achieved'),
                      _format(targets, 'l0') + ' / ' + _format(rows, 'l0'),
                      f"{sum(r['activity_drift'] for r in rows)}/5"]
            values.extend(_format(rows, key, 100) for key in ('matched_l1', 'matched_l2', 'fresh'))
            lines.append(f"| {m} | {d} | " + " | ".join(values) + f" | {status} |")

    with TemporaryDirectory() as folder:
        extra = Path(folder) / 'matched.csv'
        metrics(extra, groups, {})
        with table.open(newline='') as src, extra.open(newline='') as new:
            header = next(csv.reader(src))
            reader = csv.DictReader(new)
            require(header == reader.fieldnames, 'Different metric schema')
            additions = list(reader)
    require(len(additions) == len(random), 'Incomplete matched metrics')
    for row, key in zip(additions, random_order(groups), strict=True):
        method, width, seed = key
        require((int(row['width']), int(row['seed'])) == (width, seed), 'Paired CSV order')
        row['method'] = f'Random matched to {method}'
    with table.open('a', newline='') as dst:
        csv.DictWriter(dst, fieldnames=header).writerows(additions)
    with summary.open('a') as dst:
        dst.write('\n'.join(lines) + '\n')


def random_order(groups):
    for (m, d), rows in groups.items():
        for r in rows:
            yield m, d, r['seed']
