"""Replay every paired result and compute document uncertainty conditional on fitted weights."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from ..artifacts import digest, read_json, save_json
from . import capture, report
from .samples import require


def paired(rows, draws):
    groups = report.validate(rows)
    by_setting = defaultdict(dict)
    for key, runs in groups.items():
        values = []
        for row in runs:
            hits = np.unpackbits(np.frombuffer(bytes.fromhex(row['correct']), dtype=np.uint8))
            require(len(hits) == 100000 and hits.mean() == row['accuracy'], 'Invalid correctness')
            values.append(hits.reshape(-1, 32).sum(axis=1))
        by_setting[key[:-2]][key[-2:]] = np.sum(values, axis=0)
    for key, results in by_setting.items():
        order = sorted(results)
        matrix = np.array([results[k] for k in order], dtype=np.int64).T
        for base, prefix in [('mlp', 'gap'), ('affine', 'vs_affine')]:
            delta = matrix - results['RAW', base][:, None]
            # Integer counts keep the result independent of BLAS reduction order.
            diff = draws @ delta.astype(np.float64) * (100 / (5 * 100000))
            endpoints = np.quantile(diff, [.025, .975], axis=0)
            for k, (low, high) in zip(order, endpoints.T):
                for row in groups[key + k]:
                    row[prefix + '_low'] = float(low)
                    row[prefix + '_high'] = float(high)


def collect(root, dest, bundle):
    from .campaign import cells
    from . import shards
    require(shards.verify(root) == read_json(root/'cache-ledger.json'), 'Cache drift')
    cfg = yaml.safe_load((root/'config.yaml').read_text())
    manifest = read_json(root/'manifest.json')
    require(digest(root/'config.yaml') == manifest['config_sha256'], 'Config drift')
    ledger = {}
    for name in ('samples','pilot','lock','manifest'):
        ledger[name] = digest(root/(name+'.json'))
    for name in ('samples','pilot'):
        require(ledger[name] == (cfg if name=="samples" else manifest["full_gate"])[name+"_hash"], 'Pilot drift')
    refs, rows = {}, []
    for path, record in cells(root):
        ledger[str(path.relative_to(root))] = digest(path)
        fields = {k: record[k] for k in ('layer','condition','n','fixed','seed','job','commit','lock')}
        c, n = record['condition'], record['n']
        for result in record['rows']:
            row = dict(result)
            other = row.pop('other')
            if fields['fixed']:
                row['overfit'] = None
            row['feature_statistics_condition'] = c
            for evaluation, stats in [(c, {}), *other.items()]:
                key = c, evaluation, n
                if key not in refs:
                    raw = capture.references(root,c,evaluation,'VAL',n)
                    refs[key] = {k:v for k,v in raw.items() if not k.endswith('_doc')}
                rows.append({**row, **fields, **stats, **refs[key], 'eval_condition':evaluation})
    require(len(ledger)==1804,'Missing confirmation cells')
    draws = np.random.default_rng(6101).multinomial(3125, np.full(3125,1/3125),
                                                   size=cfg['bootstrap']).astype(np.float64)
    paired(rows, draws)
    bundle.mkdir(exist_ok=True,parents=True)
    report.render(bundle,rows)
    save_json(dest/'ledger.json',ledger)
