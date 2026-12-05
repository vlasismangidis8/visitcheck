"""Command line.

  visitcheck brackets visits.csv --unit plant --season year --stage stage \\
      --day doy --seen seen -o brackets.csv
  visitcheck brackets npn_status.csv --npn -o brackets.csv
  visitcheck check brackets_with_predictions.csv --pred pred --by stage
  visitcheck check brackets.csv --features t1 t2 t3 --season year --by stage

The second form needs a prediction column from your own model; the third
fits a quick one from the inputs you name (needs scikit-learn).
"""
import argparse
import sys

import pandas as pd

from .brackets import brackets, from_npn
from .check import check


def main(argv=None):
    ap = argparse.ArgumentParser(prog='visitcheck')
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('brackets', help='build brackets from a visit table')
    b.add_argument('visits')
    for k in ('unit', 'season', 'stage', 'day', 'seen'):
        b.add_argument(f'--{k}')
    b.add_argument('--npn', action='store_true',
                   help='the table is a USA-NPN status and intensity file; '
                        'the five columns need not be named')
    b.add_argument('-o', '--out', default='brackets.csv')
    c = sub.add_parser('check', help='run the check on a bracket table')
    c.add_argument('table')
    c.add_argument('--pred', help='column with your model predictions')
    c.add_argument('--features', nargs='+', help='inputs for a quick model')
    c.add_argument('--season', help='season column, for the quick model')
    c.add_argument('--lo', default='lo')
    c.add_argument('--hi', default='hi')
    c.add_argument('--by')
    c.add_argument('--groups')
    c.add_argument('--max-gap', type=float,
                   help='leave out gaps wider than this many days')
    a = ap.parse_args(argv)

    if a.cmd == 'brackets':
        v = pd.read_csv(a.visits, low_memory=False)
        if a.npn:
            v = from_npn(v, stage=a.stage)
            out = brackets(v, 'plant', 'year', 'stage', 'doy', 'seen')
            if 'site' in v:
                out = out.merge(v[['plant', 'site']].drop_duplicates('plant'),
                                on='plant', how='left')
        else:
            missing = [k for k in ('unit', 'season', 'stage', 'day', 'seen')
                       if getattr(a, k) is None]
            if missing:
                sys.exit('name the columns: ' + ', '.join(f'--{k}' for k in missing)
                         + ' (or give --npn for a USA-NPN file)')
            out = brackets(v, a.unit, a.season, a.stage, a.day, a.seen)
        out.to_csv(a.out, index=False)
        print(out.censor.value_counts().to_string())
        print(f'-> {a.out}')
        return 0

    t = pd.read_csv(a.table)
    pred = a.pred
    if pred is None:
        if not (a.features and a.season):
            sys.exit('give --pred, or --features and --season for a quick model')
        from .fit import quick_predictions
        t = t[pd.notna(t[a.hi]) & (t[a.hi] != float('inf'))].copy()
        parts = []
        for _, g in (t.groupby(a.by, sort=False) if a.by else [(None, t)]):
            g = g.copy()
            g['_quick'] = quick_predictions(g, a.features, a.hi, a.season)
            parts.append(g)
        t, pred = pd.concat(parts), '_quick'
    res = check(t, pred, lo=a.lo, hi=a.hi, by=a.by, groups=a.groups,
                max_gap=a.max_gap)
    with pd.option_context('display.width', 160, 'display.max_colwidth', 90):
        print(res.round(3).to_string(index=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
