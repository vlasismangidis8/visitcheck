"""The check: do recorded dates get later as the gap between visits grows?

Take any model that predicts when a stage happens, and for each record its
error against the recorded date (prediction minus recorded date). Draw a
straight line through the error against the gap between the two visits.

  flat (slope near 0)       a wider gap does not make the recorded date
                            later: there is no lateness that grows with
                            the gap, as when visits are timed to the
                            stage. Keep the recorded dates. A delay that
                            is the same behind every gap would not show.
  falling (near -0.5)       each extra day of gap makes the recorded date
                            about half a day later: visits followed a fixed
                            schedule, and the dates are late

-0.5 is the value when the onset is equally likely anywhere in the gap. A
mixture of the two kinds of visit gives a value in between, roughly -0.5
times the share of visits that ignored the plant. The values that separate
the two cases also depend on how well the model's inputs can predict the
gap itself, so for a firm reading simulate both cases on your own records
(see the README). The thresholds below come from wheat and tree archives
where that was done.
"""
import numpy as np
import pandas as pd

SOUND_ABOVE = -0.10      # point estimate above this, upper CI above -0.05
LATE_BELOW = -0.25       # point estimate below this, upper CI below -0.15
RISING_ABOVE = 0.03      # lower CI above this: neither kind of visit does it


def gap_slope(residual, gap, groups=None, n_boot=1000, seed=0, max_gap=None):
    """Slope of residual on gap, with a bootstrap interval.

    max_gap  leave out records whose gap is wider than this. A gap that
             spans a dormant season or a lapse in monitoring is of another
             kind: the onset is not equally likely anywhere in it, and
             pooled with ordinary gaps it flattens or even reverses the line

    groups  optional labels (plant, field, observer); the bootstrap then
            resamples whole groups, since records of one unit are not
            independent
    """
    r = np.asarray(residual, float)
    x = np.asarray(gap, float)
    ok = np.isfinite(r) & np.isfinite(x) & (x > 0)
    if max_gap is not None:
        ok &= x <= max_gap
    r, x = r[ok], x[ok]
    if len(x) < 10 or np.ptp(x) == 0:
        return dict(slope=np.nan, ci_lo=np.nan, ci_hi=np.nan, n=int(len(x)))
    b = float(np.polyfit(x, r, 1)[0])
    rng = np.random.default_rng(seed)
    boots = []
    if groups is None:
        for _ in range(n_boot):
            i = rng.integers(0, len(x), len(x))
            if np.ptp(x[i]) > 0:
                boots.append(np.polyfit(x[i], r[i], 1)[0])
    else:
        gr = np.asarray(groups)[ok]
        labels, inv = np.unique(gr, return_inverse=True)
        members = [np.flatnonzero(inv == k) for k in range(len(labels))]
        for _ in range(n_boot):
            pick = rng.integers(0, len(labels), len(labels))
            i = np.concatenate([members[k] for k in pick])
            if np.ptp(x[i]) > 0:
                boots.append(np.polyfit(x[i], r[i], 1)[0])
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return dict(slope=b, ci_lo=float(lo), ci_hi=float(hi), n=int(len(x)))


def reading(slope, ci_hi, ci_lo=None):
    """A plain-language reading of one slope.

    A clearly rising line comes from neither kind of visit. It usually
    means gaps of different kinds are pooled, for example gaps inside the
    growing season with gaps that span a dormant one, whose different
    widths can flip the sign of the pooled line.
    """
    if not np.isfinite(slope):
        return 'too few records with both visits'
    if ci_lo is not None and np.isfinite(ci_lo) and ci_lo > RISING_ABOVE:
        return ('rising line: gaps of different kinds may be pooled (for '
                'example ones spanning a dormant season); split them and '
                'check again')
    if slope > SOUND_ABOVE and ci_hi > -0.05:
        return ('no lateness that grows with the gap: keep the recorded '
                'dates and do not train on the gap')
    if slope < LATE_BELOW and ci_hi < -0.15:
        return 'dates run late with the gap: train on the gap between visits'
    share = min(max(slope / -0.5, 0.0), 1.0)
    return (f'in between: roughly {share:.0%} of visits behave like a fixed '
            f'schedule; simulate both cases on your records before deciding')


def check(table, prediction, lo='lo', hi='hi', by=None, groups=None,
          n_boot=1000, seed=0, max_gap=None):
    """Run the check on a table of brackets and predictions.

    table       one row per record, with the bracket ends `lo` and `hi`
                (hi is the recorded date)
    prediction  column name, or an array aligned with the table
    by          optional column to report separately (stage, species)
    groups      optional column for the grouped bootstrap
    max_gap     optional upper limit on the gap, in days (see gap_slope)

    Only records with both ends enter the line; the others have no gap.
    """
    t = table.copy()
    t['_pred'] = t[prediction] if isinstance(prediction, str) else np.asarray(prediction, float)
    t['_res'] = t['_pred'] - t[hi]
    t['_gap'] = t[hi] - t[lo]
    parts = [(None, t)] if by is None else list(t.groupby(by, sort=False))
    rows = []
    for key, g in parts:
        s = gap_slope(g['_res'], g['_gap'],
                      None if groups is None else g[groups], n_boot, seed,
                      max_gap)
        row = {} if by is None else {by: key}
        row.update(s)
        used = np.isfinite(g['_gap']) & (g['_gap'] > 0)
        if max_gap is not None:
            used &= g['_gap'] <= max_gap
        row['mean_gap'] = float(g['_gap'][used].mean())
        row['reading'] = reading(s['slope'], s['ci_hi'], s['ci_lo'])
        rows.append(row)
    return pd.DataFrame(rows)
